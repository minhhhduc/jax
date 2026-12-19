//! Port of core cases from `jax/tests/jaxpr_util_test.py`.
use jax::_src::core::{
    CoreIrValue, Jaxpr, JaxprConstructionRuntime, JaxprEqnContextProvider, SourceError,
};
use jax::_src::effects::Effects;
use jax::_src::jaxpr_util::{all_eqns, count_eqns};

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
fn jaxpr_util_empty_jaxpr() {
    let jaxpr = Jaxpr::new_normal(&Ctx, vec![], vec![], vec![], vec![], Effects::new(), None, false, None)
        .unwrap();
    assert!(all_eqns(&jaxpr).is_empty());
    assert!(count_eqns(&jaxpr).is_empty());
}
