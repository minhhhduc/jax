//! Port of `jax/_src/debugging.py` (debugging effects and the debugger
//! re-exports).

pub use crate::_src::debugger::*;

use std::sync::Arc;
use std::sync::Once;

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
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
        crate::_src::effects::partial_eval_kept_effects.add_type::<DebugEffect>();
        crate::_src::effects::partial_eval_kept_effects.add_type::<OrderedDebugEffect>();
    });
}

/// Registers the debug effects in the source effect registries.
pub fn register_debug_effects() {
    register_debug_effect_types();
}

/// The source's effect registries after [`register_debug_effects`].
pub fn registered_debug_effect_sets() -> [&'static EffectTypeSet; 6] {
    register_debug_effect_types();
    [
        &crate::_src::effects::ordered_effects,
        &crate::_src::effects::lowerable_effects,
        &crate::_src::effects::control_flow_allowed_effects,
        &crate::_src::effects::remat_allowed_effects,
        &crate::_src::effects::custom_derivatives_allowed_effects,
        &crate::_src::effects::partial_eval_kept_effects,
    ]
}

pub type DebugHostCallback =
    Arc<dyn Fn(&[CoreIrValue]) -> Result<(), CoreIrError> + Send + Sync>;

#[derive(Clone)]
pub struct DebugCallbackSpec {
    pub ordered: bool,
    pub partitioned: bool,
    callback: DebugHostCallback,
}

impl DebugCallbackSpec {
    pub fn invoke(&self, args: &[CoreIrValue]) -> Result<(), CoreIrError> {
        (self.callback)(args)
    }
}

pub fn debug_callback(
    callback: DebugHostCallback,
    ordered: bool,
    partitioned: bool,
) -> DebugCallbackSpec {
    register_debug_effects();
    DebugCallbackSpec {
        ordered,
        partitioned,
        callback,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DebugPrintSpec {
    pub format: String,
    pub ordered: bool,
    pub partitioned: bool,
    pub placeholder_count: usize,
}

pub fn debug_print(
    format: impl Into<String>,
    arg_count: usize,
    ordered: bool,
    partitioned: bool,
) -> Result<DebugPrintSpec, CoreIrError> {
    let format = format.into();
    let placeholder_count = count_format_placeholders(&format)?;
    if placeholder_count != arg_count {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!(
                "Unused positional arguments: expected {placeholder_count}, got {arg_count}"
            ),
        )));
    }
    register_debug_effects();
    Ok(DebugPrintSpec {
        format,
        ordered,
        partitioned,
        placeholder_count,
    })
}

/// Source `debug_log`, sharing the debug-print frontend contract.
pub fn debug_log(
    format: impl Into<String>,
    arg_count: usize,
    ordered: bool,
    partitioned: bool,
) -> Result<DebugPrintSpec, CoreIrError> {
    debug_print(format, arg_count, ordered, partitioned)
}

fn count_format_placeholders(format: &str) -> Result<usize, CoreIrError> {
    let chars: Vec<char> = format.chars().collect();
    let mut count = 0;
    let mut index = 0;
    while index < chars.len() {
        match chars[index] {
            '{' if chars.get(index + 1) == Some(&'{') => index += 2,
            '}' if chars.get(index + 1) == Some(&'}') => index += 2,
            '{' if chars.get(index + 1) == Some(&'}') => {
                count += 1;
                index += 2;
            }
            '{' | '}' => {
                return Err(CoreIrError::Source(SourceError::new(
                    SourceErrorClass::ValueError,
                    "invalid debug_print format: unmatched brace",
                )));
            }
            _ => index += 1,
        }
    }
    Ok(count)
}
