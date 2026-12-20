use jax::_src::core::{
    AbstractValueRef, Atom, CoreIrValue, Jaxpr, JaxprConstructionRuntime, JaxprEqnContext,
    JaxprEqnContextProvider, JaxprParams, ShapedArray, SourceError, SourceErrorClass, Var,
    new_jaxpr_eqn,
    primitive, primitive_ref,
};
use jax::_src::dtypes::DType;
use jax::_src::effects::Effects;
use jax::_src::source_info_util::new_source_info;
use jax::_src::stages::Wrapped;
use num_bigint::BigInt;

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

#[test]
fn wrapped_lowers_jaxpr_to_inspectable_stablehlo_text() {
    let aval = AbstractValueRef::new(ShapedArray::new(vec![BigInt::from(2)], DType::Float32, false));
    let x = Var::new(aval.clone());
    let y = Var::new(aval.clone());
    let out = Var::new(aval);
    let eqn = new_jaxpr_eqn(
        vec![Atom::Var(x.clone()), Atom::Var(y.clone())],
        vec![out.clone()],
        primitive_ref(&primitive("mul")),
        JaxprParams::default(),
        Effects::new(),
        Some(new_source_info()),
        JaxprEqnContext::new(&Ctx).unwrap(),
    );
    let jaxpr = Jaxpr::new_normal(
        &Ctx,
        vec![],
        vec![x, y],
        vec![Atom::Var(out)],
        vec![eqn],
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap();

    let wrapped = Wrapped::new("mul_fn", jaxpr);
    assert_eq!(wrapped.module_name(), "mul_fn");
    let lowered = wrapped.lower().unwrap();
    assert_eq!(lowered.module_name(), "mul_fn");
    assert!(lowered.as_text().contains("stablehlo.multiply"));
    assert_eq!(lowered.compiler_ir(None).unwrap(), lowered.as_text());
    assert!(matches!(
        lowered.compiler_ir(Some("hlo")),
        Err(jax::_src::core::CoreIrError::UnsupportedProvider { .. })
    ));
    let error = lowered.compiler_ir(Some("unknown")).unwrap_err();
    assert_eq!(error.source_class(), Some(SourceErrorClass::ValueError));
    assert_eq!(error.to_string(), "unknown dialect: unknown");
}
