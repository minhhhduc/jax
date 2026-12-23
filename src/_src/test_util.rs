//! Event counters used by the translated `jax._src.test_util` helpers.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use num_bigint::BigInt;

use super::core::{CoreIrValue, SourceError, SourceErrorClass};
use super::util::{self, TestEventListener};

#[derive(Default)]
struct EventThreadLocalState {
    counts: Arc<Mutex<HashMap<String, BigInt>>>,
    nested_device_put_count: BigInt,
    lower_jaxpr_to_fun_counts: Option<Arc<Mutex<HashMap<String, BigInt>>>>,
    collect_lowered_jaxprs: Option<Arc<Mutex<Vec<Vec<CoreIrValue>>>>>,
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
        {
            let mut counts = state.counts.lock().expect("test event count lock poisoned");
            let count = counts
                .entry(name.to_owned())
                .or_insert_with(|| BigInt::from(0));
            *count += 1;
        }

        if name == "batched_device_put_start" {
            if state.nested_device_put_count == BigInt::from(0) {
                let mut counts = state.counts.lock().expect("test event count lock poisoned");
                let count = counts
                    .entry("batched_device_put".to_owned())
                    .or_insert_with(|| BigInt::from(0));
                *count += 1;
            }
            state.nested_device_put_count += 1;
        } else if name == "batched_device_put_end" {
            state.nested_device_put_count -= 1;
        } else if name == "lower_jaxpr_to_fun" {
            if let Some(lower_counts) = state.lower_jaxpr_to_fun_counts.clone() {
                if args.is_empty() {
                    return Err(value_error(
                        "not enough values to unpack (expected 1, got 0)",
                    ));
                }
                if args.len() > 1 {
                    return Err(value_error("too many values to unpack (expected 1)"));
                }
                let Some(function_name) = args[0].downcast_ref::<String>() else {
                    return Err(SourceError::new(
                        SourceErrorClass::NotImplementedError,
                        "non-string lower_jaxpr_to_fun keys are not implemented",
                    ));
                };
                let mut lower_counts = lower_counts.lock().expect("lowering count lock poisoned");
                let count = lower_counts
                    .entry(function_name.clone())
                    .or_insert_with(|| BigInt::from(0));
                *count += 1;
            }
        } else if name == "mlir.collect_lowered_jaxprs"
            && let Some(collection) = state.collect_lowered_jaxprs.clone()
        {
            collection
                .lock()
                .expect("lowered jaxpr collection lock poisoned")
                .push(args.to_vec());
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
        let counts = EVENT_STATE.with(|state| Arc::clone(&state.borrow().counts));
        let before = counts
            .lock()
            .expect("test event count lock poisoned")
            .get(&self.event)
            .cloned()
            .unwrap_or_default();
        EventCountGuard {
            event: self.event.clone(),
            before,
        }
    }
}

impl EventCountGuard {
    pub fn count(&self) -> BigInt {
        EVENT_STATE.with(|state| {
            let state = state.borrow();
            state
                .counts
                .lock()
                .expect("test event count lock poisoned")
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
    handle: SubjaxprToHloConversionHandle,
}

#[derive(Clone)]
pub struct SubjaxprToHloConversionHandle {
    function_name: String,
    counts: Arc<Mutex<HashMap<String, BigInt>>>,
}

impl SubjaxprToHloConversionHandle {
    pub fn count(&self) -> Result<BigInt, SourceError> {
        let counts = self.counts.lock().expect("lowering count lock poisoned");
        let matches: Vec<_> = counts
            .iter()
            .filter(|(name, _)| name.contains(&self.function_name))
            .collect();
        match matches.as_slice() {
            [(_, value)] => Ok((*value).clone()),
            [] => Err(value_error(
                "not enough values to unpack (expected at least 1, got 0)",
            )),
            _ => Err(SourceError::new(
                SourceErrorClass::Exception,
                format!("ambiguous name: {}", self.function_name),
            )),
        }
    }
}

impl SubjaxprToHloConversionGuard {
    pub fn handle(&self) -> SubjaxprToHloConversionHandle {
        self.handle.clone()
    }

    pub fn count(&self) -> Result<BigInt, SourceError> {
        self.handle.count()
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
            return Err(SourceError::new(SourceErrorClass::AssertionError, ""));
        }
        let counts = Arc::new(Mutex::new(HashMap::new()));
        state.lower_jaxpr_to_fun_counts = Some(Arc::clone(&counts));
        Ok(SubjaxprToHloConversionGuard {
            handle: SubjaxprToHloConversionHandle {
                function_name: function_name.into(),
                counts,
            },
        })
    })
}

pub struct CollectLoweredJaxprsGuard {
    handle: LoweredJaxprsHandle,
}

#[derive(Clone)]
pub struct LoweredJaxprsHandle {
    collection: Arc<Mutex<Vec<Vec<CoreIrValue>>>>,
}

impl LoweredJaxprsHandle {
    pub fn entries(&self) -> Vec<Vec<CoreIrValue>> {
        self.collection
            .lock()
            .expect("lowered jaxpr collection lock poisoned")
            .clone()
    }
}

impl CollectLoweredJaxprsGuard {
    pub fn handle(&self) -> LoweredJaxprsHandle {
        self.handle.clone()
    }

    pub fn entries(&self) -> Vec<Vec<CoreIrValue>> {
        self.handle.entries()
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
            return Err(SourceError::new(SourceErrorClass::AssertionError, ""));
        }
        let collection = Arc::new(Mutex::new(Vec::new()));
        state.collect_lowered_jaxprs = Some(Arc::clone(&collection));
        Ok(CollectLoweredJaxprsGuard {
            handle: LoweredJaxprsHandle { collection },
        })
    })
}

#[path = "test_util_contract.rs"]
mod test_util_contract;
pub use test_util_contract::*;
