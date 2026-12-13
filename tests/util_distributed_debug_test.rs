use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use jax::_src::core::{SourceError, SourceErrorClass};
use jax::_src::logging_config;
use jax::_src::util::{DistributedDebugConfig, SourceStrProtocol, distributed_debug_log};

fn test_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(())).lock().unwrap()
}

#[derive(Clone)]
struct Probe {
    text: &'static str,
    calls: Arc<AtomicUsize>,
    error: Option<&'static str>,
}

impl SourceStrProtocol for Probe {
    fn source_str(&self) -> Result<String, SourceError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        match self.error {
            Some(message) => Err(SourceError::new(SourceErrorClass::RuntimeError, message)),
            None => Ok(self.text.to_owned()),
        }
    }
}

#[derive(Debug, Eq, PartialEq)]
struct ConfigFailure(&'static str);

struct FailingConfig;

impl DistributedDebugConfig for FailingConfig {
    type Error = ConfigFailure;

    fn distributed_debug_enabled(&self) -> Result<bool, Self::Error> {
        Err(ConfigFailure("config provider failed"))
    }
}

fn capture_output() -> Arc<Mutex<Vec<String>>> {
    let output = Arc::new(Mutex::new(Vec::new()));
    let captured = Arc::clone(&output);
    logging_config::set_output_sink(Some(Arc::new(move |record| {
        captured.lock().unwrap().push(record.message.clone());
    })));
    output
}

#[test]
fn disabled_does_not_iterate_or_format_pairs() {
    let _guard = test_lock();
    let output = capture_output();
    output.lock().unwrap().clear();
    let next_calls = Arc::new(AtomicUsize::new(0));
    let next_calls_for_iter = Arc::clone(&next_calls);
    let pairs = std::iter::from_fn(move || {
        next_calls_for_iter.fetch_add(1, Ordering::SeqCst);
        Some(Ok::<_, SourceError>(("heading", "value")))
    });

    assert!(distributed_debug_log(&false, pairs).is_ok());
    assert_eq!(next_calls.load(Ordering::SeqCst), 0);
    assert!(output.lock().unwrap().is_empty());
    logging_config::set_output_sink(None);
}

#[test]
fn config_failure_keeps_error_and_does_not_touch_pairs_or_logger() {
    let _guard = test_lock();
    let output = capture_output();
    output.lock().unwrap().clear();
    let next_calls = Arc::new(AtomicUsize::new(0));
    let next_calls_for_iter = Arc::clone(&next_calls);
    let pairs = std::iter::from_fn(move || {
        next_calls_for_iter.fetch_add(1, Ordering::SeqCst);
        Some(Ok::<_, SourceError>(("heading", "value")))
    });

    assert_eq!(
        distributed_debug_log(&FailingConfig, pairs),
        Err(ConfigFailure("config provider failed"))
    );
    assert_eq!(next_calls.load(Ordering::SeqCst), 0);
    assert!(output.lock().unwrap().is_empty());
    logging_config::set_output_sink(None);
}

#[test]
fn enabled_formats_heading_then_details_and_emits_one_warning() {
    let _guard = test_lock();
    let output = capture_output();
    output.lock().unwrap().clear();
    assert!(
        distributed_debug_log(
            &true,
            vec![
                Ok::<_, SourceError>(("heading", "value")),
                Ok(("label", "detail"))
            ],
        )
        .is_ok()
    );
    assert_eq!(
        output.lock().unwrap().as_slice(),
        ["\nDISTRIBUTED_DEBUG_BEGIN\nheading: value\n  label: detail\nDISTRIBUTED_DEBUG_END"]
    );
    logging_config::set_output_sink(None);
}

#[test]
fn formatting_failure_keeps_prior_lines_and_uses_exact_fallback() {
    let _guard = test_lock();
    let output = capture_output();
    output.lock().unwrap().clear();
    let calls = Arc::new(AtomicUsize::new(0));
    let good = Probe {
        text: "heading",
        calls: Arc::clone(&calls),
        error: None,
    };
    let bad = Probe {
        text: "ignored",
        calls: Arc::clone(&calls),
        error: Some("value failed"),
    };
    assert!(distributed_debug_log(&true, vec![(good.clone(), good), (bad.clone(), bad)],).is_ok());
    assert_eq!(calls.load(Ordering::SeqCst), 3);
    assert_eq!(
        output.lock().unwrap().as_slice(),
        [
            "\nDISTRIBUTED_DEBUG_BEGIN\nheading: heading\nDISTRIBUTED_DEBUG logging failed!\nvalue failed\nDISTRIBUTED_DEBUG_END"
        ]
    );
    logging_config::set_output_sink(None);
}

#[test]
fn empty_pairs_are_caught_by_formatting_boundary() {
    let _guard = test_lock();
    let output = capture_output();
    output.lock().unwrap().clear();
    assert!(
        distributed_debug_log::<_, Vec<Result<(String, String), SourceError>>>(&true, Vec::new(),)
            .is_ok()
    );
    assert_eq!(
        output.lock().unwrap().as_slice(),
        [
            "\nDISTRIBUTED_DEBUG_BEGIN\nDISTRIBUTED_DEBUG logging failed!\ntuple index out of range\nDISTRIBUTED_DEBUG_END"
        ]
    );
    logging_config::set_output_sink(None);
}

#[test]
fn macro_shares_function_core_and_evaluates_arguments_once() {
    let _guard = test_lock();
    let output = capture_output();
    output.lock().unwrap().clear();
    let config_evaluations = Arc::new(AtomicUsize::new(0));
    let config_counter = Arc::clone(&config_evaluations);
    let pairs_evaluations = Arc::new(AtomicUsize::new(0));
    let pairs_counter = Arc::clone(&pairs_evaluations);
    let result = jax::macros::_src::util::distributed_debug_log!(
        {
            config_counter.fetch_add(1, Ordering::SeqCst);
            true
        },
        {
            pairs_counter.fetch_add(1, Ordering::SeqCst);
            vec![Ok::<_, SourceError>(("heading", "value"))]
        },
    );
    assert!(result.is_ok());
    assert_eq!(config_evaluations.load(Ordering::SeqCst), 1);
    assert_eq!(pairs_evaluations.load(Ordering::SeqCst), 1);
    logging_config::set_output_sink(None);
}
