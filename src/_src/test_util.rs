//! Event counters used by the translated `jax._src.test_util` helpers.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;

use num_bigint::BigInt;

use super::core::{CoreIrValue, SourceError, SourceErrorClass};
use super::util::{self, TestEventListener};

#[derive(Default)]
struct EventThreadLocalState {
    counts: HashMap<String, BigInt>,
    nested_device_put_count: BigInt,
    lower_jaxpr_to_fun_counts: Option<HashMap<String, BigInt>>,
    collect_lowered_jaxprs: Option<Vec<Vec<CoreIrValue>>>,
}

thread_local! {
    static EVENT_STATE: RefCell<EventThreadLocalState> =
        RefCell::new(EventThreadLocalState::default());
}

fn unit_value() -> CoreIrValue {
    Arc::new(()) as CoreIrValue
}

fn value_error(message: impl Into<String>) -> SourceError {
    SourceError::new(SourceErrorClass::ValueError, message)
}

/// Install the listener explicitly; Rust has no import-time execution.
pub fn initialize_event_listener() {
    let listener: TestEventListener = Arc::new(event_listener);
    util::set_test_event_listener(Some(listener));
}

/// Handle one event emitted through [`util::test_event`].
pub fn event_listener(name: &str, args: &[CoreIrValue]) -> Result<CoreIrValue, SourceError> {
    EVENT_STATE.with(|state| {
        let mut state = state.borrow_mut();
        let count = state
            .counts
            .entry(name.to_owned())
            .or_insert_with(|| BigInt::from(0));
        *count += 1;

        if name == "batched_device_put_start" {
            if state.nested_device_put_count == BigInt::from(0) {
                let count = state
                    .counts
                    .entry("batched_device_put".to_owned())
                    .or_insert_with(|| BigInt::from(0));
                *count += 1;
            }
            state.nested_device_put_count += 1;
        } else if name == "batched_device_put_end" {
            state.nested_device_put_count -= 1;
        } else if name == "lower_jaxpr_to_fun" {
            let Some(function_name) = args
                .first()
                .and_then(|value| value.downcast_ref::<String>())
            else {
                return Err(value_error(
                    "lower_jaxpr_to_fun expects a string function name",
                ));
            };
            if args.len() != 1 {
                return Err(value_error(
                    "lower_jaxpr_to_fun expects exactly one argument",
                ));
            }
            if let Some(counts) = state.lower_jaxpr_to_fun_counts.as_mut() {
                let count = counts
                    .entry(function_name.clone())
                    .or_insert_with(|| BigInt::from(0));
                *count += 1;
            }
        } else if name == "mlir.collect_lowered_jaxprs"
            && let Some(collection) = state.collect_lowered_jaxprs.as_mut()
        {
            collection.push(args.to_vec());
        }

        Ok(unit_value())
    })
}

#[derive(Clone, Debug)]
pub struct EventCountFactory {
    event: String,
}

/// Entered counter; `count` reads the current thread's TLS on every call.
pub struct EventCountGuard {
    event: String,
    before: BigInt,
}

impl EventCountFactory {
    pub fn enter(&self) -> EventCountGuard {
        let before = EVENT_STATE.with(|state| {
            state
                .borrow()
                .counts
                .get(&self.event)
                .cloned()
                .unwrap_or_default()
        });
        EventCountGuard {
            event: self.event.clone(),
            before,
        }
    }
}

impl EventCountGuard {
    pub fn count(&self) -> BigInt {
        EVENT_STATE.with(|state| {
            state
                .borrow()
                .counts
                .get(&self.event)
                .cloned()
                .unwrap_or_default()
                - &self.before
        })
    }
}

pub fn count_events(event: impl Into<String>) -> EventCountFactory {
    EventCountFactory {
        event: event.into(),
    }
}

macro_rules! event_counter_aliases {
    ($(($name:ident, $event:literal)),+ $(,)?) => {
        $(
            pub fn $name() -> EventCountFactory {
                count_events($event)
            }
        )+
    };
}

event_counter_aliases!(
    (count_device_put, "batched_device_put"),
    (count_device_put_fast_path_hit, "batched_copy_array"),
    (count_pjit_cpp_cache_miss, "jit_cpp_cache_miss"),
    (count_jit_tracing_cache_miss, "trace_to_jaxpr"),
    (count_aot_jit_cpp_cache_miss, "stages_compiled_call"),
    (count_jit_and_pmap_lowerings, "lower_jaxpr_to_module"),
    (count_jit_compilation_cache_miss, "pxla_cached_compilation"),
    (
        count_compilation_after_persistent_cache_miss,
        "compile_after_persistent_compilation_miss"
    ),
    (count_jax_array_shard_arg_calls, "_array_shard_arg"),
    (count_infer_params_cache_miss, "infer_params_cache_miss"),
);

pub struct SubjaxprToHloConversionGuard {
    function_name: String,
}

impl SubjaxprToHloConversionGuard {
    pub fn count(&self) -> Result<BigInt, SourceError> {
        EVENT_STATE.with(|state| {
            let state = state.borrow();
            let counts = state
                .lower_jaxpr_to_fun_counts
                .as_ref()
                .ok_or_else(|| value_error("subjaxpr count context is not active"))?;
            let matches: Vec<_> = counts
                .iter()
                .filter(|(name, _)| name.contains(&self.function_name))
                .collect();
            match matches.as_slice() {
                [(_, value)] => Ok((*value).clone()),
                [] => Err(value_error(format!(
                    "no function name contains {}",
                    self.function_name
                ))),
                _ => Err(value_error(format!(
                    "ambiguous name: {}",
                    self.function_name
                ))),
            }
        })
    }
}

impl Drop for SubjaxprToHloConversionGuard {
    fn drop(&mut self) {
        EVENT_STATE.with(|state| state.borrow_mut().lower_jaxpr_to_fun_counts = None);
    }
}

pub fn count_subjaxpr_to_hlo_conversion(
    function_name: impl Into<String>,
) -> Result<SubjaxprToHloConversionGuard, SourceError> {
    EVENT_STATE.with(|state| {
        let mut state = state.borrow_mut();
        if state.lower_jaxpr_to_fun_counts.is_some() {
            return Err(value_error("subjaxpr count context is already active"));
        }
        state.lower_jaxpr_to_fun_counts = Some(HashMap::new());
        Ok(SubjaxprToHloConversionGuard {
            function_name: function_name.into(),
        })
    })
}

pub struct CollectLoweredJaxprsGuard;

impl CollectLoweredJaxprsGuard {
    pub fn entries(&self) -> Vec<Vec<CoreIrValue>> {
        EVENT_STATE.with(|state| {
            state
                .borrow()
                .collect_lowered_jaxprs
                .clone()
                .unwrap_or_default()
        })
    }
}

impl Drop for CollectLoweredJaxprsGuard {
    fn drop(&mut self) {
        EVENT_STATE.with(|state| state.borrow_mut().collect_lowered_jaxprs = None);
    }
}

pub fn collect_lowered_jaxprs() -> Result<CollectLoweredJaxprsGuard, SourceError> {
    EVENT_STATE.with(|state| {
        let mut state = state.borrow_mut();
        if state.collect_lowered_jaxprs.is_some() {
            return Err(value_error("lowered jaxpr collection is already active"));
        }
        state.collect_lowered_jaxprs = Some(Vec::new());
        Ok(CollectLoweredJaxprsGuard)
    })
}
