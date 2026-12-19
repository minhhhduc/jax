use jax::_src::core::{
    AbstractValueRef, Atom, CoreIrValue, Jaxpr, JaxprConstructionRuntime, JaxprEqnContext,
    JaxprEqnContextProvider, JaxprParams, ShapedArray, SourceError, Var, new_jaxpr_eqn,
    primitive, primitive_ref,
};
use jax::_src::dtypes::DType;
use jax::_src::effects::Effects;
use jax::_src::source_info_util::new_source_info;
use jax::experimental::x64_context::{disable_x64, enable_x64, is_x64_enabled};
use jax::tools::jax_to_ir::jax_to_stablehlo;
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
fn x64_context_and_jax_to_ir_work() {
    assert!(!is_x64_enabled());
    enable_x64(|| {
        assert!(is_x64_enabled());
        disable_x64(|| {
            assert!(!is_x64_enabled());
        });
        assert!(is_x64_enabled());
    });
    assert!(!is_x64_enabled());

    let aval = AbstractValueRef::new(ShapedArray::new(vec![BigInt::from(2)], DType::Float32, false));
    let x = Var::new(aval.clone());
    let out = Var::new(aval);
    let eqn = new_jaxpr_eqn(
        vec![Atom::Var(x.clone())],
        vec![out.clone()],
        primitive_ref(&primitive("abs")),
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
    let ir = jax_to_stablehlo("abs_tool", &jaxpr).unwrap();
    assert!(ir.contains("stablehlo.abs"));
}
