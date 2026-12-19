//! Port of core cases from `jax/tests/jax_to_ir_test.py`.
use jax::_src::core::{
    CoreIrValue, Jaxpr, JaxprConstructionRuntime, JaxprEqnContextProvider, SourceError,
};
use jax::_src::effects::Effects;
use jax::tools::jax_to_ir::jax_to_stablehlo;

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
fn jax_to_ir_lowers_empty_jaxpr() {
    let jaxpr = Jaxpr::new_normal(&Ctx, vec![], vec![], vec![], vec![], Effects::new(), None, false, None)
        .unwrap();
    let ir = jax_to_stablehlo("empty_mod", &jaxpr).unwrap();
    assert!(ir.contains("empty_mod"));
}
