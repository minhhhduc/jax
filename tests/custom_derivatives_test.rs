use std::collections::HashMap;
use std::sync::{Arc, RwLock};

use indexmap::IndexMap;
use jax::_src::core::{
    AbstractValue, AbstractValueRef, CoreIrError, CoreIrValue, JaxprConstructionRuntime,
    JaxprEqnContext, JaxprEqnContextProvider, SourceError, SourceErrorClass,
};
use jax::_src::custom_derivatives::{
    CustomJvp, CustomVJPPrimal, CustomVjp, Residuals, closure_convert, custom_gradient,
    custom_jvp_call_p, custom_vjp_call_p, custom_vjp_primal_tree_values, unreachable_error,
};
use jax::_src::interpreters::partial_eval::{
    DynamicJaxprTracer, PartialEvalRuntime, PartialEvalValueProvider,
};
use jax::_src::linear_util::{DebugInfo, ResultPaths, wrap_init};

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

impl PartialEvalRuntime for TestRuntime {
    fn current_jaxpr_eqn_context(&self) -> Result<JaxprEqnContext, SourceError> {
        JaxprEqnContext::new(&EmptyCtxProvider)
    }
}

#[derive(Clone, Debug)]
struct F64Aval;

impl AbstractValue for F64Aval {
    fn source_repr(&self) -> Result<String, SourceError> {
        Ok("f64[]".to_owned())
    }
}

struct TestValProvider;

impl PartialEvalValueProvider for TestValProvider {
    fn typeof_val(&self, val: &CoreIrValue) -> Result<AbstractValueRef, CoreIrError> {
        if val.downcast_ref::<f64>().is_some() {
            Ok(AbstractValueRef::new(F64Aval))
        } else {
            Err(CoreIrError::NotImplemented {
                method: "typeof_val",
            })
        }
    }

    fn valid_jaxtype(&self, val: &CoreIrValue) -> bool {
        val.downcast_ref::<f64>().is_some()
    }

    fn is_literalable(&self, _val: &CoreIrValue) -> bool {
        false
    }
}

#[test]
fn custom_jvp_vjp_and_gradient_work() {
    assert_eq!(
        custom_jvp_call_p().name().ok().as_deref(),
        Some("custom_jvp_call")
    );
    assert_eq!(
        custom_vjp_call_p().name().ok().as_deref(),
        Some("custom_vjp_call")
    );

    let f_jvp = jax::macros::_src::custom_derivatives::custom_jvp!(
        "scaled_sin",
        Arc::new(|args| {
            let k = *args[0].downcast_ref::<f64>().unwrap();
            let x = *args[1].downcast_ref::<f64>().unwrap();
            Ok(Arc::new(k * x.sin()) as CoreIrValue)
        }),
        vec![0],
    )
    .with_symbolic_zeros(true);
    assert!(f_jvp.symbolic_zeros());

    let missing = f_jvp
        .call_jvp(
            &[Arc::new(2.0_f64), Arc::new(0.0_f64)],
            &[Arc::new(1.0_f64)],
        )
        .unwrap_err();
    assert_eq!(missing.class, SourceErrorClass::AttributeError);

    f_jvp.defjvp(Arc::new(|nondiff, primals, tangents| {
        let k = *nondiff[0].downcast_ref::<f64>().unwrap();
        let x = *primals[0].downcast_ref::<f64>().unwrap();
        let dx = *tangents[0].downcast_ref::<f64>().unwrap();
        Ok((
            Arc::new(k * x.sin()) as CoreIrValue,
            Arc::new(k * x.cos() * dx) as CoreIrValue,
        ))
    }));
    let (p, t) = f_jvp
        .call_jvp(
            &[Arc::new(3.0_f64), Arc::new(0.0_f64)],
            &[Arc::new(2.0_f64)],
        )
        .unwrap();
    assert_eq!(*p.downcast_ref::<f64>().unwrap(), 0.0);
    assert_eq!(*t.downcast_ref::<f64>().unwrap(), 6.0);

    // defjvps composing multiple differentiable args
    let mul_jvp = CustomJvp::new(
        "mul",
        Arc::new(|args| {
            let a = *args[0].downcast_ref::<f64>().unwrap();
            let b = *args[1].downcast_ref::<f64>().unwrap();
            Ok(Arc::new(a * b) as CoreIrValue)
        }),
        vec![],
    );
    mul_jvp.defjvps(
        vec![
            Some(Arc::new(|da, primals, _| {
                let da = *da.downcast_ref::<f64>().unwrap();
                let b = *primals[1].downcast_ref::<f64>().unwrap();
                Ok(Arc::new(da * b) as CoreIrValue)
            })),
            Some(Arc::new(|db, primals, _| {
                let db = *db.downcast_ref::<f64>().unwrap();
                let a = *primals[0].downcast_ref::<f64>().unwrap();
                Ok(Arc::new(a * db) as CoreIrValue)
            })),
        ],
        Arc::new(|x, y| {
            let xv = *x.downcast_ref::<f64>().unwrap();
            let yv = *y.downcast_ref::<f64>().unwrap();
            Ok(Arc::new(xv + yv) as CoreIrValue)
        }),
        Arc::new(|_| Ok(Arc::new(0.0_f64) as CoreIrValue)),
    );
    let (mp, mt) = mul_jvp
        .call_jvp(
            &[Arc::new(3.0_f64), Arc::new(4.0_f64)],
            &[Arc::new(1.0_f64), Arc::new(2.0_f64)],
        )
        .unwrap();
    assert_eq!(*mp.downcast_ref::<f64>().unwrap(), 12.0);
    assert_eq!(*mt.downcast_ref::<f64>().unwrap(), 10.0);

    // custom_vjp
    let f_vjp = jax::macros::_src::custom_derivatives::custom_vjp!(
        "sq_vjp",
        Arc::new(|args| {
            let scale = *args[0].downcast_ref::<f64>().unwrap();
            let x = *args[1].downcast_ref::<f64>().unwrap();
            Ok(Arc::new(scale * x * x) as CoreIrValue)
        }),
        vec![0],
    );
    assert!(
        f_vjp
            .call_vjp(&[Arc::new(1.0_f64), Arc::new(2.0_f64)])
            .is_err()
    );
    f_vjp.defvjp(
        Arc::new(|nondiff, args| {
            let scale = *nondiff[0].downcast_ref::<f64>().unwrap();
            let x = *args[0].downcast_ref::<f64>().unwrap();
            Ok((Arc::new(scale * x * x) as CoreIrValue, Arc::new(x)))
        }),
        Arc::new(|nondiff, res, ct| {
            let scale = *nondiff[0].downcast_ref::<f64>().unwrap();
            let x = *res.downcast_ref::<f64>().unwrap();
            let g = *ct.downcast_ref::<f64>().unwrap();
            Ok(vec![Arc::new(2.0 * scale * x * g) as CoreIrValue])
        }),
        false,
    );
    let (vp, pullback) = f_vjp
        .call_vjp(&[Arc::new(2.0_f64), Arc::new(3.0_f64)])
        .unwrap();
    assert_eq!(*vp.downcast_ref::<f64>().unwrap(), 18.0);
    let cts = pullback(Arc::new(1.0_f64)).unwrap();
    assert_eq!(*cts[0].downcast_ref::<f64>().unwrap(), 12.0);

    // custom_gradient
    let cg = jax::macros::_src::custom_derivatives::custom_gradient!(
        "clip_grad",
        Arc::new(|args| {
            let x = *args[0].downcast_ref::<f64>().unwrap();
            Ok((
                Arc::new(x * x) as CoreIrValue,
                Arc::new(|_nd, _res, ct| {
                    let g = *ct.downcast_ref::<f64>().unwrap();
                    Ok(vec![Arc::new(g * 99.0) as CoreIrValue])
                }),
            ))
        }),
    );
    let (cg_val, cg_pb) = cg.call_vjp(&[Arc::new(5.0_f64)]).unwrap();
    assert_eq!(*cg_val.downcast_ref::<f64>().unwrap(), 25.0);
    assert_eq!(
        *cg_pb(Arc::new(2.0_f64)).unwrap()[0]
            .downcast_ref::<f64>()
            .unwrap(),
        198.0
    );
    let cg_direct = custom_gradient(
        "clip_direct",
        Arc::new(|args| {
            let x = *args[0].downcast_ref::<f64>().unwrap();
            Ok((
                Arc::new(x) as CoreIrValue,
                Arc::new(|_nd, _res, ct| Ok(vec![ct])),
            ))
        }),
    );
    assert_eq!(
        *cg_direct
            .call_primal(&[Arc::new(3.0_f64)])
            .unwrap()
            .downcast_ref::<f64>()
            .unwrap(),
        3.0
    );

    let pv = vec![CustomVJPPrimal::new(Arc::new(1.0_f64), true)];
    assert_eq!(custom_vjp_primal_tree_values(&pv).len(), 1);
    let _res = Residuals(vec![Arc::new(1.0_f64)]);
    let _vjp_struct: &CustomVjp = &cg;
    let _err = unreachable_error(SourceErrorClass::TypeError, "no rule");

    // closure_convert
    let closed_val: CoreIrValue = Arc::new(5.0_f64);
    let runtime = TestRuntime;
    let provider = TestValProvider;
    let dbg = DebugInfo::new(
        "cc",
        "cc test.py:1",
        Some(vec!["x".to_owned()]),
        ResultPaths::Unknown,
    );
    let closed_copy = Arc::clone(&closed_val);
    let wf = wrap_init(
        "cc",
        Arc::new(move |args, _kwargs| {
            let x = args[0]
                .downcast_ref::<DynamicJaxprTracer>()
                .unwrap()
                .clone();
            Ok(Arc::new(vec![Arc::new(x) as CoreIrValue, Arc::clone(&closed_copy)]) as CoreIrValue)
        }),
        None,
        dbg,
    );
    let (jaxpr, consts) = jax::macros::_src::custom_derivatives::closure_convert!(
        &wf,
        &[AbstractValueRef::new(F64Aval)],
        &provider,
        &runtime,
    )
    .unwrap();
    assert_eq!(consts.len(), 1);
    assert!(Arc::ptr_eq(&consts[0], &closed_val));
    assert_eq!(jaxpr.outvars().read().unwrap().len(), 2);
    let _ = (
        HashMap::<usize, usize>::new(),
        IndexMap::<String, usize>::new(),
        RwLock::new(0),
    );
    let _ = closure_convert(&wf, &[AbstractValueRef::new(F64Aval)], &provider, &runtime).unwrap();
}
