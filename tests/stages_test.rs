use std::sync::Arc;

use indexmap::IndexMap;
use jax::_src::abstract_arrays::shaped_abstractify;
use jax::_src::core::{
    AbstractValueRef, Atom, CoreIrError, CoreIrValue, EvalOutput, Jaxpr, JaxprConstructionRuntime,
    JaxprEqn, JaxprEqnContext, JaxprEqnContextProvider, JaxprEvalProvider, JaxprParams, Primitive,
    ShapedArray, SourceError, SourceErrorClass, Var, eval_jaxpr, new_jaxpr_eqn, primitive_ref,
};
use jax::_src::dtypes::{DType, DtypeConfig};
use jax::_src::effects::Effects;
use jax::_src::linear_util::{DebugInfo, ResultPaths};
use jax::_src::stages::{
    CompilerOptions, DeviceAssignmentMismatch, DeviceAssignmentMismatchError, Executable, Lowering,
    LoweringBackend, MismatchType, Traced, make_args_info,
};
use jax::_src::tree_util::{PyTreeValue, tracing_registry, treedef_tuple_tracing_registry};
use jax::ShapeDtypeStruct;

struct EmptyCtxProvider;

impl JaxprEqnContextProvider for EmptyCtxProvider {
    fn current_xla_metadata(&self) -> Result<Option<Vec<(String, CoreIrValue)>>, SourceError> {
        Ok(None)
    }

    fn jaxpr_eqn_ctx_values(&self) -> Result<Vec<CoreIrValue>, SourceError> {
        Ok(Vec::new())
    }
}

struct TestRuntime;

impl JaxprConstructionRuntime for TestRuntime {
    fn enable_checks(&self) -> bool {
        false
    }
}

struct ScalarEvalProvider;

impl JaxprEvalProvider for ScalarEvalProvider {
    fn bind_primitive(
        &mut self,
        eqn: &JaxprEqn,
        args: &[CoreIrValue],
        _bind_params: JaxprParams,
        _source_info: &jax::_src::source_info_util::SourceInfo,
    ) -> Result<EvalOutput, CoreIrError> {
        if eqn.primitive().name().ok().as_deref() == Some("stage_add_one") {
            let v = *args[0].downcast_ref::<f64>().unwrap();
            return Ok(EvalOutput::Single(Arc::new(v + 1.0) as CoreIrValue));
        }
        Err(CoreIrError::NotImplemented { method: "unknown" })
    }
}

struct JaxprBackend;

struct JaxprLowering {
    jaxpr: Jaxpr,
    consts: Vec<CoreIrValue>,
}

struct JaxprExecutable {
    jaxpr: Jaxpr,
    consts: Vec<CoreIrValue>,
}

impl LoweringBackend for JaxprBackend {
    fn lower(&self, traced: &Traced) -> Result<Arc<dyn Lowering>, SourceError> {
        Ok(Arc::new(JaxprLowering {
            jaxpr: traced.jaxpr.clone(),
            consts: traced.consts.clone(),
        }))
    }
}

impl Lowering for JaxprLowering {
    fn compile(
        &self,
        _options: Option<&CompilerOptions>,
    ) -> Result<Arc<dyn Executable>, SourceError> {
        Ok(Arc::new(JaxprExecutable {
            jaxpr: self.jaxpr.clone(),
            consts: self.consts.clone(),
        }))
    }

    fn as_text(&self, dialect: Option<&str>) -> Result<String, SourceError> {
        Ok(format!(
            "dialect={} eqns={}",
            dialect.unwrap_or("stablehlo"),
            self.jaxpr.eqns().read().unwrap().len()
        ))
    }
}

impl Executable for JaxprExecutable {
    fn call(&self, args_flat: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, SourceError> {
        let mut eval = ScalarEvalProvider;
        eval_jaxpr(&self.jaxpr, &self.consts, args_flat, false, &mut eval).map_err(|err| {
            SourceError::new(
                SourceErrorClass::RuntimeError,
                format!("eval failed: {err:?}"),
            )
        })
    }

    fn as_text(&self) -> Result<String, SourceError> {
        Ok("compiled_jaxpr_exec".to_owned())
    }
}

#[test]
fn shape_dtype_struct_make_args_info_and_staged_execution() {
    let f64_aval = ShapedArray::new([2, 3], DType::Float64, false);
    let sds = ShapeDtypeStruct::like(&f64_aval).with_sharding(Some(Arc::new("sharded".to_owned())));
    assert_eq!(sds.shape(), &[2, 3]);
    assert_eq!(sds.dtype(), DType::Float64);
    assert_eq!(sds.ndim(), 2);
    assert_eq!(sds.size(), 6);
    assert!(sds.sharding().is_some());
    assert_eq!(sds.to_shaped_array(), f64_aval);
    assert_eq!(sds.to_string(), "ShapeDtypeStruct(float64[2,3])");

    let cfg = DtypeConfig::default();
    let abstracted = shaped_abstractify(&sds, &cfg).unwrap();
    assert_eq!(abstracted, f64_aval);

    let reg = tracing_registry();
    let x_leaf: PyTreeValue = Arc::new(1.0_f64);
    let (_, leaf_td) = reg.flatten(&x_leaf, None).unwrap();
    let pair_td = treedef_tuple_tracing_registry(&[leaf_td.clone(), leaf_td.clone()]);
    let args_td = treedef_tuple_tracing_registry(&[pair_td, leaf_td.clone()]);

    let aval_ref = AbstractValueRef::new(ShapedArray::new([], DType::Float64, false));
    let info = jax::macros::_src::stages::make_args_info!(
        &args_td,
        &[aval_ref.clone(), aval_ref.clone(), aval_ref.clone()],
        &[1],
    )
    .unwrap();
    let direct = make_args_info(
        &args_td,
        &[aval_ref.clone(), aval_ref.clone(), aval_ref.clone()],
        &[1],
    )
    .unwrap();
    assert_eq!(
        info.iter().map(|a| a.donated).collect::<Vec<_>>(),
        vec![false, false, true]
    );
    assert_eq!(
        direct.iter().map(|a| a.donated).collect::<Vec<_>>(),
        vec![false, false, true]
    );

    // Stage -> Lower -> Compile -> Call pipeline
    let runtime = TestRuntime;
    let ctx = JaxprEqnContext::new(&EmptyCtxProvider).unwrap();
    let p = Primitive::new("stage_add_one");
    let v_in = Var::new(aval_ref.clone());
    let v_out = Var::new(aval_ref.clone());
    let jaxpr = Jaxpr::new_normal(
        &runtime,
        vec![],
        vec![v_in.clone()],
        vec![Atom::Var(v_out.clone())],
        vec![new_jaxpr_eqn(
            vec![Atom::Var(v_in)],
            vec![v_out],
            primitive_ref(&p),
            Arc::new(std::sync::RwLock::new(IndexMap::new())),
            Effects::new(),
            None,
            ctx,
        )],
        Effects::new(),
        Some(DebugInfo::new(
            "stage",
            "s test.py:1",
            None,
            ResultPaths::Unknown,
        )),
        false,
        None,
    )
    .unwrap();

    let single_args_td = treedef_tuple_tracing_registry(std::slice::from_ref(&leaf_td));
    let traced = Traced {
        jaxpr,
        consts: Vec::new(),
        in_tree: single_args_td.clone(),
        out_tree: leaf_td,
        args_info: make_args_info(&single_args_td, &[aval_ref], &[]).unwrap(),
        out_info: Arc::new(ShapeDtypeStruct::new([], DType::Float64, false)),
    };
    let lowered = traced.lower(&JaxprBackend).unwrap();
    assert_eq!(lowered.as_text(None).unwrap(), "dialect=stablehlo eqns=1");
    assert!(lowered.cost_analysis().unwrap().is_none());

    let compiled = lowered.compile(None).unwrap();
    assert_eq!(compiled.as_text().unwrap(), "compiled_jaxpr_exec");
    assert!(compiled.memory_analysis().unwrap().is_none());

    let res = compiled
        .call_args(&[Arc::new(4.5_f64) as PyTreeValue])
        .unwrap();
    assert_eq!(*res.downcast_ref::<f64>().unwrap(), 5.5_f64);

    let flat_res = compiled
        .call_flat(&[Arc::new(9.0_f64) as CoreIrValue])
        .unwrap();
    assert_eq!(*flat_res[0].downcast_ref::<f64>().unwrap(), 10.0_f64);

    // Mismatched PyTree structure returns TypeError
    let err = compiled
        .call_args(&[
            Arc::new(1.0_f64) as PyTreeValue,
            Arc::new(2.0_f64) as PyTreeValue,
        ])
        .unwrap_err();
    assert_eq!(err.class, SourceErrorClass::TypeError);

    let mm = DeviceAssignmentMismatch::new(MismatchType::ArgSharding, "shard mismatch");
    let mm_err = DeviceAssignmentMismatchError::new("mismatch", vec![mm]);
    assert_eq!(mm_err.to_string(), "mismatch");
    assert_eq!(mm_err.mismatches.len(), 1);
}
