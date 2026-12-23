//! Port checks for `jax/_src/pallas/fuser/custom_evaluate.py`.

use std::sync::Arc;

use jax::_src::core::{
    AbstractValueRef, Atom, CoreIrError, CoreIrValue, EvalOutput, Effects, Jaxpr, JaxprEqnContext,
    JaxprConstructionRuntime, JaxprEqnContextProvider, JaxprEvalProvider, JaxprParams, ShapedArray,
    SourceError, Var, new_jaxpr_eqn, primitive, primitive_ref,
};
use jax::_src::dtypes::DType;
use jax::_src::pallas::fuser::custom_evaluate::{
    CustomEvaluateSettings, DISALLOWED_PRIMITIVES, custom_evaluate_jaxpr, evaluate_boundary,
    validate_jaxpr_for_custom_evaluate,
};
use jax::_src::source_info_util::new_source_info;

struct Ctx;
impl JaxprEqnContextProvider for Ctx {
    fn current_xla_metadata(&self) -> Result<Option<Vec<(String, CoreIrValue)>>, SourceError> {
        Ok(None)
    }
    fn jaxpr_eqn_ctx_values(&self) -> Result<Vec<CoreIrValue>, SourceError> {
        Ok(Vec::new())
    }
}
impl JaxprConstructionRuntime for Ctx {
    fn enable_checks(&self) -> bool {
        false
    }
}

struct NegateProvider;
impl JaxprEvalProvider for NegateProvider {
    fn bind_primitive(
        &mut self,
        _eqn: &jax::_src::core::JaxprEqn,
        args: &[CoreIrValue],
        _params: JaxprParams,
        _source_info: &jax::_src::source_info_util::SourceInfo,
    ) -> Result<EvalOutput, CoreIrError> {
        let value = *args[0]
            .downcast_ref::<i64>()
            .expect("the test passes an i64 argument");
        Ok(EvalOutput::Single(Arc::new(-value)))
    }
}

fn source_error(error: CoreIrError) -> SourceError {
    match error {
        CoreIrError::Source(error) => error,
        other => panic!("expected a source error, got {other:?}"),
    }
}

fn negate_jaxpr() -> Jaxpr {
    let aval = AbstractValueRef::new(ShapedArray::new(
        vec![num_bigint::BigInt::from(1)],
        DType::Int64,
        false,
    ));
    let x = Var::new(aval.clone());
    let out = Var::new(aval);
    let eqn = new_jaxpr_eqn(
        vec![Atom::Var(x.clone())],
        vec![out.clone()],
        primitive_ref(&primitive("negate")),
        JaxprParams::default(),
        Effects::new(),
        Some(new_source_info()),
        JaxprEqnContext::new(&Ctx).unwrap(),
    );
    Jaxpr::new_normal(
        &Ctx,
        Vec::new(),
        vec![x],
        vec![Atom::Var(out)],
        vec![eqn],
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap()
}

#[test]
fn validation_rejects_transpose_when_disallowed() {
    assert_eq!(DISALLOWED_PRIMITIVES, ["scan", "while", "cond"]);
    let jaxpr = negate_jaxpr();
    assert!(CustomEvaluateSettings::default().allow_transpose);
    assert!(validate_jaxpr_for_custom_evaluate(CustomEvaluateSettings::default(), &jaxpr).is_ok());

    let transpose_eqn = {
        let aval = AbstractValueRef::new(ShapedArray::new(
            vec![num_bigint::BigInt::from(1)],
            DType::Int64,
            false,
        ));
        let x = Var::new(aval.clone());
        let out = Var::new(aval);
        new_jaxpr_eqn(
            vec![Atom::Var(x.clone())],
            vec![out.clone()],
            primitive_ref(&primitive("transpose")),
            JaxprParams::default(),
            Effects::new(),
            Some(new_source_info()),
            JaxprEqnContext::new(&Ctx).unwrap(),
        )
    };
    let aval = AbstractValueRef::new(ShapedArray::new(
        vec![num_bigint::BigInt::from(1)],
        DType::Int64,
        false,
    ));
    let x = Var::new(aval.clone());
    let out = Var::new(aval);
    let jaxpr = Jaxpr::new_normal(
        &Ctx,
        Vec::new(),
        vec![x],
        vec![Atom::Var(out)],
        vec![transpose_eqn],
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap();
    assert!(validate_jaxpr_for_custom_evaluate(CustomEvaluateSettings::default(), &jaxpr).is_ok());
    assert!(source_error(
        validate_jaxpr_for_custom_evaluate(
            CustomEvaluateSettings {
                allow_transpose: false
            },
            &jaxpr
        )
        .unwrap_err()
    )
    .message()
    .contains("Transpose not allowed."));
}

#[test]
fn custom_evaluate_runs_through_the_provider() {
    let jaxpr = negate_jaxpr();
    let mut provider = NegateProvider;
    let outputs = custom_evaluate_jaxpr(
        CustomEvaluateSettings::default(),
        &jaxpr,
        &[],
        &[Arc::new(7i64)],
        &mut provider,
    )
    .unwrap();
    assert_eq!(outputs.len(), 1);
    assert_eq!(*outputs[0].downcast_ref::<i64>().unwrap(), -7);

    assert!(source_error(evaluate_boundary())
        .message()
        .contains("needs fuser_utils.make_jaxpr tracing"));
}
