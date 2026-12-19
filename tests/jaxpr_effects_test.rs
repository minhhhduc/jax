//! Port of `jax/tests/jaxpr_effects_test.py`.

use jax::_src::effects::{EffectTypeSet, Effects};

#[test]
fn effects_and_effect_type_set_start_empty() {
    let e = Effects::new();
    assert!(e.is_empty());
    let ts = EffectTypeSet::new();
    assert!(ts.is_empty());
}
