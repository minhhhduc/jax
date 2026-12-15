use std::any::{Any, TypeId};
use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use indexmap::IndexMap;
use jax::_src::ad_util::{self, AdUtilProvider, SymbolicZero, Zero};
use jax::_src::api::{
    ApiDiffProvider, DeviceRuntimeProvider, GradOptions, JitOptions, block_until_ready,
    clear_caches, copy_to_host_async, current_named_scope_stack, detect_parent_trace, device_get,
    device_put, disable_jit, effects_barrier, eval_shape, grad, hessian, is_jit_disabled, jacfwd,
    jacobian, jacrev, jit, jvp, linear_transpose, linearize, live_arrays, make_jaxpr, named_scope,
    value_and_grad, vjp, vmap,
};
use jax::_src::core::{
    AbstractValueRef, CoreIrError, CoreIrValue, EvalOutput, Jaxpr, JaxprConstructionRuntime,
    JaxprEqn, JaxprEqnContext, JaxprEqnContextProvider, JaxprEvalProvider, JaxprParams, JaxprTuple,
    Primitive, PrimitiveRef, ShapedArray, SourceError, SourceErrorClass, eval_jaxpr, primitive_ref,
};
use jax::_src::dtypes::DType;
use jax::_src::interpreters::ad::{
    self, AdProvider, JVPTrace, JVPTracer, LinearizeTrace, LinearizeTracer,
    bind_primitive_with_parent, defjvp, deflinear,
};
use jax::_src::interpreters::batching::{
    self, BatchDim, BatchProvider, BatchTrace, BatchTracer, OutAxisDest,
    bind_batch_primitive_with_parent, register_fancy_batcher,
};
use jax::_src::interpreters::partial_eval::{
    DynamicJaxprTrace, DynamicJaxprTracer, PartialEvalRuntime, PartialEvalValueProvider,
};
use jax::_src::linear_util::{DebugInfo, ResultPaths, wrap_init};
use jax::_src::stages::{CompilerOptions, Executable, Lowering, LoweringBackend, Traced};
use jax::_src::tree_util::{PyTreeTuple, PyTreeValue};

struct EmptyCtxProvider;

impl JaxprEqnContextProvider for EmptyCtxProvider {
    fn current_xla_metadata(&self) -> Result<Option<Vec<(String, CoreIrValue)>>, SourceError> {
        Ok(None)
    }

    fn jaxpr_eqn_ctx_values(&self) -> Result<Vec<CoreIrValue>, SourceError> {
        Ok(Vec::new())
    }
}

struct TestPrims {
    add: Primitive,
    mul: Primitive,
    sq: Primitive,
}

static TEST_PRIMS: OnceLock<TestPrims> = OnceLock::new();

fn prims() -> &'static TestPrims {
    TEST_PRIMS.get_or_init(|| {
        let add = Primitive::new("api_add");
        let mul = Primitive::new("api_mul");
        let sq = Primitive::new("api_sq");

        let abs_first: jax::_src::core::PrimitiveCallback =
            Arc::new(|args, _| Ok(Arc::clone(&args[0])));
        add.def_abstract_eval(Arc::clone(&abs_first));
        mul.def_abstract_eval(Arc::clone(&abs_first));
        sq.def_abstract_eval(abs_first);
        add.def_impl(Arc::new(|args, _| {
            if let (Some(a), Some(b)) =
                (args[0].downcast_ref::<f64>(), args[1].downcast_ref::<f64>())
            {
                Ok(Arc::new(a + b) as CoreIrValue)
            } else {
                let va = as_vec_f64(&args[0]);
                let vb = as_vec_f64(&args[1]);
                Ok(Arc::new(
                    va.into_iter()
                        .zip(vb)
                        .map(|(a, b)| a + b)
                        .collect::<Vec<_>>(),
                ) as CoreIrValue)
            }
        }));
        mul.def_impl(Arc::new(|args, _| {
            if let (Some(a), Some(b)) =
                (args[0].downcast_ref::<f64>(), args[1].downcast_ref::<f64>())
            {
                Ok(Arc::new(a * b) as CoreIrValue)
            } else {
                let va = as_vec_f64(&args[0]);
                let vb = as_vec_f64(&args[1]);
                Ok(Arc::new(
                    va.into_iter()
                        .zip(vb)
                        .map(|(a, b)| a * b)
                        .collect::<Vec<_>>(),
                ) as CoreIrValue)
            }
        }));
        sq.def_impl(Arc::new(|args, _| {
            if let Some(a) = args[0].downcast_ref::<f64>() {
                Ok(Arc::new(a * a) as CoreIrValue)
            } else {
                let va = as_vec_f64(&args[0]);
                Ok(Arc::new(va.into_iter().map(|a| a * a).collect::<Vec<_>>()) as CoreIrValue)
            }
        }));

        ad::ensure_ad_builtin_rules();
        batching::ensure_batching_builtin_rules();
        ad_util::register_raw_jaxval_adder(
            TypeId::of::<f64>(),
            Arc::new(|x, y| Ok(Arc::new(as_f64(x) + as_f64(y)) as CoreIrValue)),
        );
        ad_util::register_raw_jaxval_adder(
            TypeId::of::<Vec<f64>>(),
            Arc::new(|x, y| {
                let va = as_vec_f64(x);
                let vb = as_vec_f64(y);
                Ok(Arc::new(
                    va.into_iter()
                        .zip(vb)
                        .map(|(a, b)| a + b)
                        .collect::<Vec<_>>(),
                ) as CoreIrValue)
            }),
        );
        ad_util::register_aval_zeros_liker(
            TypeId::of::<ShapedArray>(),
            Arc::new(|aval| {
                let s = aval.downcast_ref::<ShapedArray>().unwrap();
                if s.ndim() == 0 {
                    Ok(Arc::new(0.0_f64) as CoreIrValue)
                } else {
                    Ok(Arc::new(vec![0.0_f64; s.size()]) as CoreIrValue)
                }
            }),
        );

        let mul_ref = primitive_ref(&mul);

        defjvp(
            &add,
            vec![
                Some(Arc::new(|_parent, dx, _primals, _params, _prov| Ok(dx))),
                Some(Arc::new(|_parent, dy, _primals, _params, _prov| Ok(dy))),
            ],
        );
        deflinear(
            &add,
            Arc::new(|ct, _primals, _params, _prov| Ok(vec![Some(Arc::clone(&ct)), Some(ct)])),
        );

        ad::defbilinear(
            &mul,
            Arc::new({
                let m = mul_ref.clone();
                move |ct, _x, y, params, prov| {
                    let parent = detect_parent_trace(&[Arc::clone(&ct), Arc::clone(y)]);
                    bind_primitive_with_parent(
                        parent.as_ref(),
                        &m,
                        &[ct, Arc::clone(y)],
                        params,
                        prov,
                    )
                }
            }),
            Arc::new({
                let m = mul_ref.clone();
                move |ct, x, _y, params, prov| {
                    let parent = detect_parent_trace(&[Arc::clone(x), Arc::clone(&ct)]);
                    bind_primitive_with_parent(
                        parent.as_ref(),
                        &m,
                        &[Arc::clone(x), ct],
                        params,
                        prov,
                    )
                }
            }),
        );

        defjvp(
            &sq,
            vec![Some(Arc::new({
                let m = mul_ref.clone();
                move |parent, dx, primals, params, prov| {
                    let x = Arc::clone(&primals[0]);
                    let two = Arc::new(2.0_f64) as CoreIrValue;
                    let two_x = bind_primitive_with_parent(parent, &m, &[two, x], params, prov)?;
                    bind_primitive_with_parent(parent, &m, &[two_x, dx], params, prov)
                }
            }))],
        );

        // Batching rules for add, mul, sq over Vec<f64> / f64
        register_fancy_batcher(
            &add,
            Arc::new(|_parent, axis_data, args, dims, _params, prov| {
                let x = batching::bdim_at_front(
                    None,
                    Arc::clone(&args[0]),
                    &dims[0],
                    axis_data.size,
                    None,
                    prov,
                )?;
                let y = batching::bdim_at_front(
                    None,
                    Arc::clone(&args[1]),
                    &dims[1],
                    axis_data.size,
                    None,
                    prov,
                )?;
                let xs = x.downcast_ref::<Vec<f64>>().unwrap();
                let ys = y.downcast_ref::<Vec<f64>>().unwrap();
                let out: Vec<f64> = xs.iter().zip(ys.iter()).map(|(a, b)| a + b).collect();
                Ok((Arc::new(out) as CoreIrValue, vec![BatchDim::Axis(0)]))
            }),
        );
        register_fancy_batcher(
            &mul,
            Arc::new(|_parent, axis_data, args, dims, _params, prov| {
                let x = batching::bdim_at_front(
                    None,
                    Arc::clone(&args[0]),
                    &dims[0],
                    axis_data.size,
                    None,
                    prov,
                )?;
                let y = batching::bdim_at_front(
                    None,
                    Arc::clone(&args[1]),
                    &dims[1],
                    axis_data.size,
                    None,
                    prov,
                )?;
                let xs = x.downcast_ref::<Vec<f64>>().unwrap();
                let ys = y.downcast_ref::<Vec<f64>>().unwrap();
                let out: Vec<f64> = xs.iter().zip(ys.iter()).map(|(a, b)| a * b).collect();
                Ok((Arc::new(out) as CoreIrValue, vec![BatchDim::Axis(0)]))
            }),
        );
        register_fancy_batcher(
            &sq,
            Arc::new(|_parent, axis_data, args, dims, _params, prov| {
                let x = batching::bdim_at_front(
                    None,
                    Arc::clone(&args[0]),
                    &dims[0],
                    axis_data.size,
                    None,
                    prov,
                )?;
                let xs = x.downcast_ref::<Vec<f64>>().unwrap();
                let out: Vec<f64> = xs.iter().map(|a| a * a).collect();
                Ok((Arc::new(out) as CoreIrValue, vec![BatchDim::Axis(0)]))
            }),
        );

        TestPrims { add, mul, sq }
    })
}

fn as_f64(val: &CoreIrValue) -> f64 {
    *val.downcast_ref::<f64>().unwrap()
}

fn as_vec_f64(val: &CoreIrValue) -> Vec<f64> {
    val.downcast_ref::<Vec<f64>>().unwrap().clone()
}

struct UnifiedProvider;

impl UnifiedProvider {
    fn eval_host(
        &self,
        primitive: &PrimitiveRef,
        args: &[CoreIrValue],
        params: &JaxprParams,
    ) -> Result<CoreIrValue, CoreIrError> {
        let name = primitive.name().map_err(CoreIrError::Source)?;
        match name.as_str() {
            "api_add" => {
                if let (Some(a), Some(b)) =
                    (args[0].downcast_ref::<f64>(), args[1].downcast_ref::<f64>())
                {
                    Ok(Arc::new(a + b))
                } else {
                    let va = as_vec_f64(&args[0]);
                    let vb = as_vec_f64(&args[1]);
                    Ok(Arc::new(
                        va.into_iter()
                            .zip(vb)
                            .map(|(a, b)| a + b)
                            .collect::<Vec<_>>(),
                    ))
                }
            }
            "api_mul" => {
                if let (Some(a), Some(b)) =
                    (args[0].downcast_ref::<f64>(), args[1].downcast_ref::<f64>())
                {
                    Ok(Arc::new(a * b))
                } else {
                    let va = as_vec_f64(&args[0]);
                    let vb = as_vec_f64(&args[1]);
                    Ok(Arc::new(
                        va.into_iter()
                            .zip(vb)
                            .map(|(a, b)| a * b)
                            .collect::<Vec<_>>(),
                    ))
                }
            }
            "api_sq" => {
                if let Some(a) = args[0].downcast_ref::<f64>() {
                    Ok(Arc::new(a * a))
                } else {
                    let va = as_vec_f64(&args[0]);
                    Ok(Arc::new(va.into_iter().map(|a| a * a).collect::<Vec<_>>()))
                }
            }
            _ => {
                if let Some(p) = primitive.as_primitive() {
                    return p.call_impl(args, params);
                }
                Err(CoreIrError::NotImplemented {
                    method: "eval_host",
                })
            }
        }
    }
}

impl JaxprConstructionRuntime for UnifiedProvider {
    fn enable_checks(&self) -> bool {
        false
    }
}

impl PartialEvalRuntime for UnifiedProvider {
    fn current_jaxpr_eqn_context(&self) -> Result<JaxprEqnContext, SourceError> {
        JaxprEqnContext::new(&EmptyCtxProvider)
    }
}

impl PartialEvalValueProvider for UnifiedProvider {
    fn typeof_val(&self, val: &CoreIrValue) -> Result<AbstractValueRef, CoreIrError> {
        let any_ref: &dyn Any = &**val;
        if any_ref.downcast_ref::<f64>().is_some() {
            return Ok(AbstractValueRef::new(ShapedArray::new(
                [],
                DType::Float64,
                false,
            )));
        }
        if let Some(v) = any_ref.downcast_ref::<Vec<f64>>() {
            return Ok(AbstractValueRef::new(ShapedArray::new(
                [v.len()],
                DType::Float64,
                false,
            )));
        }
        if let Some(i) = any_ref.downcast_ref::<i64>() {
            let _ = i;
            return Ok(AbstractValueRef::new(ShapedArray::new(
                [],
                DType::Int64,
                false,
            )));
        }
        if let Some(t) = any_ref.downcast_ref::<JVPTracer>() {
            return Ok(t.aval().clone());
        }
        if let Some(t) = any_ref.downcast_ref::<LinearizeTracer>() {
            return Ok(t.aval().clone());
        }
        if let Some(t) = any_ref.downcast_ref::<DynamicJaxprTracer>() {
            return Ok(t.aval());
        }
        if let Some(t) = any_ref.downcast_ref::<BatchTracer>() {
            return Ok(t.aval().clone());
        }
        if let Some(z) = any_ref.downcast_ref::<Zero>() {
            return Ok(z.aval.clone());
        }
        if let Some(z) = any_ref.downcast_ref::<SymbolicZero>() {
            return Ok(z.aval.clone());
        }
        Err(CoreIrError::NotImplemented {
            method: "typeof_val",
        })
    }

    fn valid_jaxtype(&self, val: &CoreIrValue) -> bool {
        PartialEvalValueProvider::typeof_val(self, val).is_ok()
    }

    fn is_literalable(&self, _val: &CoreIrValue) -> bool {
        false
    }
}

impl AdUtilProvider for UnifiedProvider {
    fn typeof_val(&self, val: &CoreIrValue) -> Result<AbstractValueRef, CoreIrError> {
        PartialEvalValueProvider::typeof_val(self, val)
    }

    fn valid_jaxtype(&self, val: &CoreIrValue) -> bool {
        PartialEvalValueProvider::valid_jaxtype(self, val)
    }
}

impl AdProvider for UnifiedProvider {
    fn eval_primitive(
        &self,
        primitive: &PrimitiveRef,
        args: &[CoreIrValue],
        params: &JaxprParams,
    ) -> Result<CoreIrValue, CoreIrError> {
        if let Some(bt) = detect_parent_trace(args).and_then(|p| {
            p.downcast_ref::<jax::_src::core::TraceRef<BatchTrace>>()
                .cloned()
        }) {
            return bind_batch_primitive_with_parent(
                Some(&(Arc::new(bt) as CoreIrValue)),
                primitive,
                args,
                params,
                self,
            );
        }
        self.eval_host(primitive, args, params)
    }

    fn custom_bind_with_parent(
        &self,
        parent_trace: &CoreIrValue,
        primitive: &PrimitiveRef,
        args: &[CoreIrValue],
        params: &JaxprParams,
    ) -> Option<Result<CoreIrValue, CoreIrError>> {
        if parent_trace
            .downcast_ref::<jax::_src::core::TraceRef<BatchTrace>>()
            .is_some()
        {
            return Some(bind_batch_primitive_with_parent(
                Some(parent_trace),
                primitive,
                args,
                params,
                self,
            ));
        }
        None
    }
}

impl ApiDiffProvider for UnifiedProvider {}

impl BatchProvider for UnifiedProvider {
    fn typeof_val(&self, val: &CoreIrValue) -> Result<AbstractValueRef, CoreIrError> {
        PartialEvalValueProvider::typeof_val(self, val)
    }

    fn aval_shape(&self, aval: &AbstractValueRef) -> Result<Vec<usize>, CoreIrError> {
        Ok(aval
            .downcast_ref::<ShapedArray>()
            .expect("ShapedArray")
            .shape()
            .to_vec())
    }

    fn valid_jaxtype(&self, val: &CoreIrValue) -> bool {
        PartialEvalValueProvider::valid_jaxtype(self, val)
    }

    fn is_literalable(&self, _val: &CoreIrValue) -> bool {
        false
    }

    fn mapped_aval(
        &self,
        size: usize,
        _bdim: usize,
        aval: &AbstractValueRef,
    ) -> Result<AbstractValueRef, CoreIrError> {
        aval.dec_rank(size, &())
    }

    fn unmapped_aval(
        &self,
        size: usize,
        _bdim: usize,
        aval: &AbstractValueRef,
        _mesh_axis: Option<&[String]>,
    ) -> Result<AbstractValueRef, CoreIrError> {
        aval.inc_rank(size, &())
    }

    fn moveaxis(
        &self,
        _parent: Option<&CoreIrValue>,
        x: CoreIrValue,
        _src: usize,
        _dst: usize,
    ) -> Result<CoreIrValue, CoreIrError> {
        Ok(x)
    }

    fn broadcast(
        &self,
        _parent: Option<&CoreIrValue>,
        x: CoreIrValue,
        sz: usize,
        _axis: usize,
        _mesh_axis: Option<&[String]>,
    ) -> Result<CoreIrValue, CoreIrError> {
        let v = as_f64(&x);
        Ok(Arc::new(vec![v; sz]))
    }

    fn sum_axis(
        &self,
        _parent: Option<&CoreIrValue>,
        x: CoreIrValue,
        _axis: usize,
    ) -> Result<CoreIrValue, CoreIrError> {
        let sum: f64 = as_vec_f64(&x).into_iter().sum();
        Ok(Arc::new(sum))
    }

    fn expand_dims(
        &self,
        _parent: Option<&CoreIrValue>,
        x: CoreIrValue,
        _dims: &[usize],
    ) -> Result<CoreIrValue, CoreIrError> {
        Ok(x)
    }

    fn eval_primitive(
        &self,
        primitive: &PrimitiveRef,
        args: &[CoreIrValue],
        params: &JaxprParams,
    ) -> Result<CoreIrValue, CoreIrError> {
        self.eval_host(primitive, args, params)
    }

    fn current_jaxpr_eqn_context(&self) -> Result<JaxprEqnContext, SourceError> {
        JaxprEqnContext::new(&EmptyCtxProvider)
    }
}

impl JaxprEvalProvider for UnifiedProvider {
    fn bind_primitive(
        &mut self,
        eqn: &JaxprEqn,
        args: &[CoreIrValue],
        bind_params: JaxprParams,
        _source_info: &jax::_src::source_info_util::SourceInfo,
    ) -> Result<EvalOutput, CoreIrError> {
        let out = self.eval_host(&eqn.primitive(), args, &bind_params)?;
        Ok(EvalOutput::Single(out))
    }
}

struct JaxprBackend;
struct JaxprLowered(Jaxpr, Vec<CoreIrValue>);
struct JaxprExec(Jaxpr, Vec<CoreIrValue>);

impl LoweringBackend for JaxprBackend {
    fn lower(&self, traced: &Traced) -> Result<Arc<dyn Lowering>, SourceError> {
        Ok(Arc::new(JaxprLowered(
            traced.jaxpr.clone(),
            traced.consts.clone(),
        )))
    }
}

impl Lowering for JaxprLowered {
    fn compile(
        &self,
        _options: Option<&CompilerOptions>,
    ) -> Result<Arc<dyn Executable>, SourceError> {
        Ok(Arc::new(JaxprExec(self.0.clone(), self.1.clone())))
    }

    fn as_text(&self, _dialect: Option<&str>) -> Result<String, SourceError> {
        Ok("jaxpr_lowered".to_owned())
    }
}

impl Executable for JaxprExec {
    fn call(&self, args_flat: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, SourceError> {
        let mut p = UnifiedProvider;
        eval_jaxpr(&self.0, &self.1, args_flat, false, &mut p).map_err(|err| {
            SourceError::new(
                SourceErrorClass::RuntimeError,
                format!("eval_jaxpr failed: {err:?}"),
            )
        })
    }

    fn as_text(&self) -> Result<String, SourceError> {
        Ok("jaxpr_exec".to_owned())
    }
}

fn empty_params() -> JaxprParams {
    Arc::new(std::sync::RwLock::new(IndexMap::new()))
}

fn op(p: &Primitive, args: &[CoreIrValue]) -> Result<CoreIrValue, SourceError> {
    let parent = detect_parent_trace(args);
    let pref = primitive_ref(p);
    bind_primitive_with_parent(
        parent.as_ref(),
        &pref,
        args,
        &empty_params(),
        &UnifiedProvider,
    )
    .map_err(|err| SourceError::new(SourceErrorClass::RuntimeError, err.to_string()))
}

fn test_dbg(name: &str) -> DebugInfo {
    DebugInfo::new(
        name,
        format!("{name} test.py:1"),
        None,
        ResultPaths::Unknown,
    )
}

#[test]
fn api_jit_make_jaxpr_eval_shape_disable_jit_and_named_scope() {
    let p = prims();
    let prov = Arc::new(UnifiedProvider);

    assert!(!is_jit_disabled());
    {
        let _g1 = jax::macros::_src::api::disable_jit!(true);
        assert!(is_jit_disabled());
        {
            let _g2 = disable_jit(false);
            assert!(!is_jit_disabled());
        }
        assert!(is_jit_disabled());
    }
    assert!(!is_jit_disabled());

    assert_eq!(current_named_scope_stack().len(), 0);
    {
        let _s1 = jax::macros::_src::api::named_scope!("layer1");
        assert_eq!(current_named_scope_stack().len(), 1);
        {
            let _s2 = named_scope("layer2");
            assert_eq!(current_named_scope_stack().len(), 2);
        }
        assert_eq!(current_named_scope_stack().len(), 1);
    }
    assert_eq!(current_named_scope_stack().len(), 0);

    // f(x, y) = sq(x) + y
    let fn_sq_add = wrap_init(
        "sq_add",
        Arc::new(move |args, _kwargs| {
            let sqx = op(&p.sq, &[Arc::clone(&args[0])])?;
            op(&p.add, &[sqx, Arc::clone(&args[1])])
        }),
        None,
        test_dbg("sq_add"),
    );

    let x_arg: PyTreeValue = Arc::new(3.0_f64);
    let y_arg: PyTreeValue = Arc::new(4.0_f64);
    let (jx, shape_opt) = jax::macros::_src::api::make_jaxpr!(
        &fn_sq_add,
        &[],
        &[Arc::clone(&x_arg), Arc::clone(&y_arg)],
        true,
        prov.as_ref(),
        prov.as_ref(),
    )
    .unwrap();
    assert_eq!(jx.eqns().read().unwrap().len(), 2);
    assert!(shape_opt.is_some());

    let es = jax::macros::_src::api::eval_shape!(
        &fn_sq_add,
        &[Arc::clone(&x_arg), Arc::clone(&y_arg)],
        prov.as_ref(),
        prov.as_ref(),
    )
    .unwrap();
    let es2 = eval_shape(
        &fn_sq_add,
        &[Arc::clone(&x_arg), Arc::clone(&y_arg)],
        prov.as_ref(),
        prov.as_ref(),
    )
    .unwrap();
    assert_eq!(
        es.downcast_ref::<jax::ShapeDtypeStruct>().unwrap(),
        es2.downcast_ref::<jax::ShapeDtypeStruct>().unwrap()
    );

    let (jx_direct, _) = make_jaxpr(
        &fn_sq_add,
        &[1],
        &[Arc::clone(&x_arg), Arc::clone(&y_arg)],
        false,
        prov.as_ref(),
        prov.as_ref(),
    )
    .unwrap();
    assert_eq!(jx_direct.invars().read().unwrap().len(), 1);

    // jit + cache hit + clear_caches + disable_jit passthrough
    let jitted = jax::macros::_src::api::jit!(
        fn_sq_add.clone(),
        JitOptions::default(),
        Arc::new(JaxprBackend),
        prov.clone(),
        prov.clone(),
    );
    let _jitted2 = jit(
        fn_sq_add,
        JitOptions::default(),
        Arc::new(JaxprBackend),
        prov.clone(),
        prov,
    );
    assert_eq!(jitted.cache_size(), 0);
    let out1 = jitted
        .call(&[Arc::clone(&x_arg), Arc::clone(&y_arg)])
        .unwrap();
    assert_eq!(as_f64(&out1), 13.0);
    assert_eq!(jitted.cache_size(), 1);
    let out2 = jitted
        .call(&[Arc::new(5.0_f64), Arc::new(2.0_f64)])
        .unwrap();
    assert_eq!(as_f64(&out2), 27.0);
    assert_eq!(jitted.cache_size(), 1);

    jax::macros::_src::api::clear_caches!();
    clear_caches();
    assert_eq!(jitted.cache_size(), 0);

    let _dg = disable_jit(true);
    let out_eager = jitted
        .call(&[Arc::clone(&x_arg), Arc::clone(&y_arg)])
        .unwrap();
    assert_eq!(as_f64(&out_eager), 13.0);
    assert_eq!(jitted.cache_size(), 0);
}

#[test]
fn api_ad_jvp_linearize_vjp_grad_jac_hessian_and_compositions() {
    let p = prims();
    let prov = Arc::new(UnifiedProvider);

    // f(x, y) = sq(x) + x * y  => df/dx = 2x + y, df/dy = x
    let poly = wrap_init(
        "poly",
        Arc::new(move |args, _kwargs| {
            let x2 = op(&p.sq, &[Arc::clone(&args[0])])?;
            let xy = op(&p.mul, &[Arc::clone(&args[0]), Arc::clone(&args[1])])?;
            op(&p.add, &[x2, xy])
        }),
        None,
        test_dbg("poly"),
    );

    let x: PyTreeValue = Arc::new(3.0_f64);
    let y: PyTreeValue = Arc::new(4.0_f64);

    // jvp at (3, 4) along (1, 2): val = 21, d = (2*3+4)*1 + 3*2 = 16
    let (pv, tv, _) = jax::macros::_src::api::jvp!(
        &poly,
        &[Arc::clone(&x), Arc::clone(&y)],
        &[Arc::new(1.0_f64), Arc::new(2.0_f64)],
        false,
        prov.as_ref(),
    )
    .unwrap();
    assert_eq!(as_f64(&pv), 21.0);
    assert_eq!(as_f64(&tv), 16.0);
    let _ = jvp(
        &poly,
        &[Arc::clone(&x), Arc::clone(&y)],
        &[Arc::new(1.0_f64), Arc::new(2.0_f64)],
        false,
        prov.as_ref(),
    )
    .unwrap();

    // linearize
    let (lp, f_lin, _) = linearize(
        &poly,
        &[Arc::clone(&x), Arc::clone(&y)],
        false,
        prov.clone(),
    )
    .unwrap();
    assert_eq!(as_f64(&lp), 21.0);
    let lt = f_lin(&[Arc::new(1.0_f64), Arc::new(2.0_f64)]).unwrap();
    assert_eq!(as_f64(&lt), 16.0);

    // vjp
    let (vp, pullback, _) = jax::macros::_src::api::vjp!(
        &poly,
        &[Arc::clone(&x), Arc::clone(&y)],
        false,
        prov.clone(),
    )
    .unwrap();
    let _ = vjp(
        &poly,
        &[Arc::clone(&x), Arc::clone(&y)],
        false,
        prov.clone(),
    )
    .unwrap();
    assert_eq!(as_f64(&vp), 21.0);
    let cts = pullback(Arc::new(2.0_f64)).unwrap();
    assert_eq!(as_f64(&cts[0]), 20.0); // 2 * (2*3 + 4)
    assert_eq!(as_f64(&cts[1]), 6.0); // 2 * 3

    // grad & value_and_grad with multi argnums
    let opts = GradOptions {
        argnums: vec![0, 1],
        ..Default::default()
    };
    let (vg_val, vg_grads, _) = jax::macros::_src::api::value_and_grad!(
        &poly,
        &[Arc::clone(&x), Arc::clone(&y)],
        &opts,
        prov.clone(),
    )
    .unwrap();
    assert_eq!(as_f64(&vg_val), 21.0);
    assert_eq!(as_f64(&vg_grads[0]), 10.0);
    assert_eq!(as_f64(&vg_grads[1]), 3.0);

    let (g_only, _) = jax::macros::_src::api::grad!(
        &poly,
        &[Arc::clone(&x), Arc::clone(&y)],
        &GradOptions::default(),
        prov.clone(),
    )
    .unwrap();
    assert_eq!(as_f64(&g_only[0]), 10.0);
    let _ = grad(
        &poly,
        &[Arc::clone(&x), Arc::clone(&y)],
        &GradOptions::default(),
        prov.clone(),
    )
    .unwrap();
    let _ = value_and_grad(
        &poly,
        &[Arc::clone(&x), Arc::clone(&y)],
        &opts,
        prov.clone(),
    )
    .unwrap();

    // has_aux
    let poly_aux = wrap_init(
        "poly_aux",
        Arc::new({
            let inner = poly.clone();
            move |args, kwargs| {
                let out = inner.call_wrapped(args, kwargs)?;
                Ok(
                    Arc::new(JaxprTuple::new(vec![out, Arc::new("aux_ok".to_owned())]))
                        as CoreIrValue,
                )
            }
        }),
        None,
        test_dbg("poly_aux"),
    );
    let (g_aux, aux_val) = grad(
        &poly_aux,
        &[Arc::clone(&x), Arc::clone(&y)],
        &GradOptions {
            has_aux: true,
            ..Default::default()
        },
        prov.clone(),
    )
    .unwrap();
    assert_eq!(as_f64(&g_aux[0]), 10.0);
    assert_eq!(aux_val.unwrap().downcast_ref::<String>().unwrap(), "aux_ok");

    // grad error checks: int rejected without allow_int, holomorphic rejected on real
    let int_err = grad(
        &poly,
        &[Arc::new(3_i64), Arc::clone(&y)],
        &GradOptions::default(),
        prov.clone(),
    )
    .unwrap_err();
    assert_eq!(int_err.class, SourceErrorClass::TypeError);

    let holo_err = grad(
        &poly,
        &[Arc::clone(&x), Arc::clone(&y)],
        &GradOptions {
            holomorphic: true,
            ..Default::default()
        },
        prov.clone(),
    )
    .unwrap_err();
    assert_eq!(holo_err.class, SourceErrorClass::ValueError);

    // jacfwd, jacrev, jacobian, hessian
    let jf = jacfwd(
        &poly,
        &[Arc::clone(&x), Arc::clone(&y)],
        &[0, 1],
        prov.clone(),
    )
    .unwrap();
    let jr = jacrev(
        &poly,
        &[Arc::clone(&x), Arc::clone(&y)],
        &[0, 1],
        prov.clone(),
    )
    .unwrap();
    let jb = jacobian(&poly, &[Arc::clone(&x), Arc::clone(&y)], &[0], prov.clone()).unwrap();
    assert_eq!(
        as_f64(&jf[0].downcast_ref::<Vec<CoreIrValue>>().unwrap()[0]),
        10.0
    );
    assert_eq!(
        as_f64(&jr[1].downcast_ref::<Vec<CoreIrValue>>().unwrap()[0]),
        3.0
    );
    assert_eq!(
        as_f64(&jb[0].downcast_ref::<Vec<CoreIrValue>>().unwrap()[0]),
        10.0
    );

    let hess = hessian(&poly, &[Arc::clone(&x), Arc::clone(&y)], &[0], prov.clone()).unwrap();
    // d^2(x^2 + xy)/dx^2 = 2.0
    assert_eq!(
        as_f64(&hess[0].downcast_ref::<Vec<CoreIrValue>>().unwrap()[0]),
        2.0
    );

    // linear_transpose
    let lin_add = wrap_init(
        "lin_add",
        Arc::new(move |args, _kwargs| op(&p.add, &[Arc::clone(&args[0]), Arc::clone(&args[1])])),
        None,
        test_dbg("lin_add"),
    );
    let lts = linear_transpose(
        &lin_add,
        &[Arc::clone(&x), Arc::clone(&y)],
        Arc::new(5.0_f64),
        prov.as_ref(),
    )
    .unwrap();
    assert_eq!(as_f64(&lts[0]), 5.0);
    assert_eq!(as_f64(&lts[1]), 5.0);

    // vmap(sq)
    let sq_fn = wrap_init(
        "sq_fn",
        Arc::new(move |args, _kwargs| op(&p.sq, &[Arc::clone(&args[0])])),
        None,
        test_dbg("sq_fn"),
    );
    let batch_x: PyTreeValue = Arc::new(vec![2.0_f64, 3.0, 5.0]);
    let vm_out = jax::macros::_src::api::vmap!(
        &sq_fn,
        &[Arc::clone(&batch_x)],
        &[Some(0)],
        &[Some(0)],
        None,
        None,
        prov.as_ref(),
    )
    .unwrap();
    assert_eq!(as_vec_f64(&vm_out), vec![4.0, 9.0, 25.0]);

    // vmap(grad(sq))([2, 3, 5]) = [4, 6, 10]
    let grad_sq_fn = wrap_init(
        "grad_sq",
        Arc::new({
            let sf = sq_fn.clone();
            let pr: Arc<dyn ApiDiffProvider> = prov.clone();
            move |args, _kwargs| {
                let (g, _) = grad(&sf, args, &GradOptions::default(), Arc::clone(&pr))?;
                Ok(Arc::clone(&g[0]))
            }
        }),
        None,
        test_dbg("grad_sq"),
    );
    let vm_grad_out = vmap(
        &grad_sq_fn,
        &[batch_x],
        &[Some(0)],
        &[Some(0)],
        None,
        None,
        prov.as_ref(),
    )
    .unwrap();
    assert_eq!(as_vec_f64(&vm_grad_out), vec![4.0, 6.0, 10.0]);

    // jit(grad(sq))(4.0) = 8.0
    let jitted_grad = jit(
        grad_sq_fn,
        JitOptions::default(),
        Arc::new(JaxprBackend),
        prov.clone(),
        prov.clone(),
    );
    let jg_out = jitted_grad.call(&[Arc::new(4.0_f64)]).unwrap();
    assert_eq!(as_f64(&jg_out), 8.0);
    let _ = PyTreeTuple(vec![Arc::new(1.0_f64)]);
    let _ = HashMap::<usize, usize>::new();
    let _ = JVPTrace::new(None, jax::_src::core::TraceTag::new());
    let _ = (
        LinearizeTrace::new,
        DynamicJaxprTrace::new,
        OutAxisDest::NotMapped,
    );
}

#[test]
fn api_device_runtime_provider_forwards_cleanly() {
    struct MockDeviceProvider;

    impl DeviceRuntimeProvider for MockDeviceProvider {
        fn device_put(
            &self,
            x: &PyTreeValue,
            _device: Option<&str>,
        ) -> Result<PyTreeValue, SourceError> {
            Ok(Arc::clone(x))
        }

        fn device_get(&self, x: &PyTreeValue) -> Result<PyTreeValue, SourceError> {
            Ok(Arc::clone(x))
        }

        fn block_until_ready(&self, x: &PyTreeValue) -> Result<PyTreeValue, SourceError> {
            Ok(Arc::clone(x))
        }

        fn copy_to_host_async(&self, _x: &PyTreeValue) -> Result<(), SourceError> {
            Ok(())
        }

        fn effects_barrier(&self) -> Result<(), SourceError> {
            Ok(())
        }

        fn live_arrays(&self, _platform: Option<&str>) -> Result<Vec<CoreIrValue>, SourceError> {
            Ok(Vec::new())
        }
    }

    let dev = MockDeviceProvider;
    let v: PyTreeValue = Arc::new(1.25_f64);
    assert_eq!(as_f64(&device_put(&v, Some("cpu"), &dev).unwrap()), 1.25);
    assert_eq!(as_f64(&device_get(&v, &dev).unwrap()), 1.25);
    assert_eq!(as_f64(&block_until_ready(&v, &dev).unwrap()), 1.25);
    copy_to_host_async(&v, &dev).unwrap();
    effects_barrier(&dev).unwrap();
    assert!(live_arrays(None, &dev).unwrap().is_empty());
}
