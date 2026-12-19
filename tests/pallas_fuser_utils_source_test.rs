//! Source-verified tests for `jax/_src/pallas/fuser/fuser_utils.py`.

use jax::_src::core::{
    CoreIrValue, Jaxpr, JaxprConstructionRuntime, JaxprEqnContextProvider, SourceError,
};
use jax::_src::effects::Effects;
use jax::_src::pallas::fuser::fuser_utils::{jaxpr_all_prims, jaxpr_total_eqns};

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
fn fuser_utils_empty_jaxpr_has_no_prims_or_eqns() {
    let j = Jaxpr::new_normal(
        &Ctx,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap();
    assert!(jaxpr_all_prims(&j).unwrap().is_empty());
    assert_eq!(jaxpr_total_eqns(&j).unwrap(), 0);
}
