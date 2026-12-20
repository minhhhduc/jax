//! Port of `jax/_src/debugging.py` (debugging effects and the debugger
//! re-exports).

pub use crate::_src::debugger::*;

use std::sync::Once;

use crate::_src::effects::{Effect, EffectValue, EffectTypeSet};

/// Source `DebugEffect`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DebugEffect;

impl std::fmt::Display for DebugEffect {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("Debug")
    }
}

impl Effect for DebugEffect {}

/// Source `debug_effect`.
pub fn debug_effect() -> EffectValue {
    static DEBUG_EFFECT: std::sync::LazyLock<EffectValue> =
        std::sync::LazyLock::new(|| EffectValue::new(DebugEffect));
    DEBUG_EFFECT.clone()
}

/// Source `OrderedDebugEffect`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OrderedDebugEffect;

impl std::fmt::Display for OrderedDebugEffect {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("OrderedDebug")
    }
}

impl Effect for OrderedDebugEffect {}

/// Source `ordered_debug_effect`.
pub fn ordered_debug_effect() -> EffectValue {
    static ORDERED_DEBUG_EFFECT: std::sync::LazyLock<EffectValue> =
        std::sync::LazyLock::new(|| EffectValue::new(OrderedDebugEffect));
    ORDERED_DEBUG_EFFECT.clone()
}

fn register_debug_effect_types() {
    static REGISTER: Once = Once::new();
    REGISTER.call_once(|| {
        crate::_src::effects::ordered_effects.add_type::<OrderedDebugEffect>();
        crate::_src::effects::lowerable_effects.add_type::<DebugEffect>();
        crate::_src::effects::lowerable_effects.add_type::<OrderedDebugEffect>();
        crate::_src::effects::control_flow_allowed_effects.add_type::<DebugEffect>();
        crate::_src::effects::control_flow_allowed_effects.add_type::<OrderedDebugEffect>();
        crate::_src::effects::remat_allowed_effects.add_type::<DebugEffect>();
        crate::_src::effects::remat_allowed_effects.add_type::<OrderedDebugEffect>();
        crate::_src::effects::custom_derivatives_allowed_effects.add_type::<DebugEffect>();
    });
}

/// Registers the debug effects in the source effect registries.
pub fn register_debug_effects() {
    register_debug_effect_types();
}

/// The source's effect registries after [`register_debug_effects`].
pub fn registered_debug_effect_sets() -> [&'static EffectTypeSet; 5] {
    register_debug_effect_types();
    [
        &crate::_src::effects::ordered_effects,
        &crate::_src::effects::lowerable_effects,
        &crate::_src::effects::control_flow_allowed_effects,
        &crate::_src::effects::remat_allowed_effects,
        &crate::_src::effects::custom_derivatives_allowed_effects,
    ]
}
