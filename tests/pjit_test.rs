use jax::_src::core::{
    AbstractValueRef, Atom, CoreIrValue, Jaxpr, JaxprConstructionRuntime, JaxprEqnContext,
    JaxprEqnContextProvider, JaxprParams, ShapedArray, SourceError, Var, new_jaxpr_eqn,
    primitive, primitive_ref,
};
use jax::_src::dtypes::DType;
use jax::_src::effects::Effects;
use jax::_src::pjit::{PjitOptions, pjit_lower};
use jax::_src::source_info_util::new_source_info;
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
fn pjit_lower_validates_options_and_emits_stablehlo() {
    let aval = AbstractValueRef::new(ShapedArray::new(vec![BigInt::from(3)], DType::Float32, false));
    let x = Var::new(aval.clone());
    let out = Var::new(aval);
    let eqn = new_jaxpr_eqn(
        vec![Atom::Var(x.clone())],
        vec![out.clone()],
        primitive_ref(&primitive("neg")),
        JaxprParams::default(),
        Effects::new(),
        Some(new_source_info()),
        JaxprEqnContext::new(&Ctx).unwrap(),
    );
    let jaxpr = Jaxpr::new_normal(
        &Ctx,
        vec![],
        vec![x],
        vec![Atom::Var(out)],
        vec![eqn],
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap();

    let ok_opts = PjitOptions {
        in_shardings_count: Some(1),
        out_shardings_count: Some(1),
        donate_argnums: vec![0],
    };
    let lowered = pjit_lower("pjit_neg", &jaxpr, &ok_opts).unwrap();
    assert!(lowered.as_text().contains("stablehlo.negate"));

    let bad_donate = PjitOptions {
        donate_argnums: vec![5],
        ..Default::default()
    };
    assert!(pjit_lower("pjit_neg", &jaxpr, &bad_donate).is_err());

    let bad_in = PjitOptions {
        in_shardings_count: Some(2),
        ..Default::default()
    };
    assert!(pjit_lower("pjit_neg", &jaxpr, &bad_in).is_err());
}
