use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use jax::monitoring::{
    self, BigInt, EventDurationListener, EventListener, EventTimeSpanListener, Metadata,
    MetadataEntry, ScalarListener, ScalarValue,
};

fn metadata(entries: &[(&str, Metadata)]) -> Vec<MetadataEntry> {
    entries
        .iter()
        .map(|(key, value)| ((*key).to_owned(), value.clone()))
        .collect()
}

static TEST_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

fn test_lock() -> MutexGuard<'static, ()> {
    TEST_LOCK.get_or_init(|| Mutex::new(())).lock().unwrap()
}

fn clear() {
    monitoring::clear_event_listeners();
    // The upstream scalar-clear quirk means scalar listeners survive a clear.
    // Keep the process-global test state isolated by removing them explicitly.
    for callback in monitoring::get_scalar_listeners() {
        let _ = monitoring::unregister_scalar_listener(callback);
    }
}

fn mark_string(log: &Arc<Mutex<Vec<&'static str>>>, label: &'static str) -> String {
    log.lock().unwrap().push(label);
    label.to_owned()
}

fn mark_integer(log: &Arc<Mutex<Vec<&'static str>>>, label: &'static str) -> i64 {
    log.lock().unwrap().push(label);
    1
}

fn mark_float(log: &Arc<Mutex<Vec<&'static str>>>, label: &'static str) -> f64 {
    log.lock().unwrap().push(label);
    1.0
}

#[test]
fn records_each_category_in_registration_order_with_ordered_metadata() {
    let _test_lock = test_lock();
    clear();

    let events = Arc::new(Mutex::new(Vec::new()));
    let event_events = Arc::clone(&events);
    let event_listener: EventListener = Arc::new(move |event, metadata| {
        event_events
            .lock()
            .unwrap()
            .push((event.to_owned(), metadata.to_vec()));
    });
    monitoring::register_event_listener(Arc::clone(&event_listener));
    monitoring::record_event_with_metadata(
        "event",
        metadata(&[
            ("first", Metadata::from("value")),
            ("second", Metadata::from(7_i64)),
        ]),
    );
    assert_eq!(
        events.lock().unwrap().as_slice(),
        &[(
            "event".to_owned(),
            metadata(&[
                ("first", Metadata::from("value")),
                ("second", Metadata::from(7_i64))
            ]),
        )]
    );

    let durations = Arc::new(Mutex::new(Vec::new()));
    let duration_events = Arc::clone(&durations);
    let duration_listener: EventDurationListener = Arc::new(move |event, duration, metadata| {
        duration_events
            .lock()
            .unwrap()
            .push((event.to_owned(), duration, metadata.to_vec()));
    });
    monitoring::register_event_duration_secs_listener(Arc::clone(&duration_listener));
    monitoring::record_event_duration_secs_with_metadata(
        "duration",
        1.5,
        metadata(&[("unit", Metadata::from("seconds"))]),
    );
    assert_eq!(durations.lock().unwrap()[0].0, "duration");
    assert_eq!(durations.lock().unwrap()[0].1, 1.5);

    let spans = Arc::new(Mutex::new(Vec::new()));
    let span_events = Arc::clone(&spans);
    let span_listener: EventTimeSpanListener = Arc::new(move |event, start, end, _| {
        span_events
            .lock()
            .unwrap()
            .push((event.to_owned(), start, end));
    });
    monitoring::register_event_time_span_listener(Arc::clone(&span_listener));
    monitoring::record_event_time_span_with_metadata("span", 2.0, 3.5, Vec::new());
    assert_eq!(
        spans.lock().unwrap().as_slice(),
        &[("span".to_owned(), 2.0, 3.5)]
    );

    let scalars = Arc::new(Mutex::new(Vec::new()));
    let scalar_events = Arc::clone(&scalars);
    let scalar_listener: ScalarListener = Arc::new(move |event, value, _| {
        scalar_events
            .lock()
            .unwrap()
            .push((event.to_owned(), value));
    });
    monitoring::register_scalar_listener(Arc::clone(&scalar_listener));
    monitoring::record_scalar_with_metadata(
        "scalar",
        ScalarValue::Int(BigInt::from(4_i64)),
        Vec::new(),
    );
    assert_eq!(
        scalars.lock().unwrap().as_slice(),
        &[("scalar".to_owned(), ScalarValue::Int(BigInt::from(4_i64)))]
    );

    clear();
}

#[test]
fn signed_integer_boundaries_are_preserved_without_narrowing() {
    let _test_lock = test_lock();
    clear();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let copy = Arc::clone(&seen);
    monitoring::register_event_listener(Arc::new(move |_, metadata| {
        copy.lock().unwrap().extend_from_slice(metadata);
    }));
    monitoring::record_event_with_metadata(
        "boundary",
        vec![("max".to_owned(), Metadata::from(i64::MAX))],
    );
    assert_eq!(
        seen.lock().unwrap().as_slice(),
        &[("max".to_owned(), Metadata::Int(BigInt::from(i64::MAX)))]
    );
    clear();
}

#[test]
fn arbitrary_precision_integer_metadata_and_scalars_are_exact() {
    let _test_lock = test_lock();
    clear();
    let beyond_u128 = BigInt::parse_bytes(
        b"340282366920938463463374607431768211456000000000000000000000000000000001",
        10,
    )
    .unwrap();
    let negative = -beyond_u128.clone();
    let metadata_seen = Arc::new(Mutex::new(Vec::new()));
    let metadata_copy = Arc::clone(&metadata_seen);
    monitoring::register_event_listener(Arc::new(move |_, metadata| {
        metadata_copy.lock().unwrap().extend_from_slice(metadata);
    }));
    monitoring::record_event_with_metadata(
        "big-metadata",
        vec![
            ("positive".to_owned(), Metadata::from(&beyond_u128)),
            ("negative".to_owned(), Metadata::from(&negative)),
            ("usize".to_owned(), Metadata::from(usize::MAX)),
            ("u128".to_owned(), Metadata::from(u128::MAX)),
        ],
    );
    assert_eq!(
        metadata_seen.lock().unwrap().as_slice(),
        &[
            ("positive".to_owned(), Metadata::Int(beyond_u128.clone())),
            ("negative".to_owned(), Metadata::Int(negative.clone())),
            ("usize".to_owned(), Metadata::Int(BigInt::from(usize::MAX))),
            ("u128".to_owned(), Metadata::Int(BigInt::from(u128::MAX))),
        ]
    );

    let scalar_seen = Arc::new(Mutex::new(Vec::new()));
    let scalar_copy = Arc::clone(&scalar_seen);
    monitoring::register_scalar_listener(Arc::new(move |_, value, _| {
        scalar_copy.lock().unwrap().push(value);
    }));
    monitoring::record_scalar("positive", &beyond_u128);
    monitoring::record_scalar("negative", &negative);
    monitoring::record_scalar("usize", usize::MAX);
    monitoring::record_scalar("u128", u128::MAX);
    assert_eq!(
        scalar_seen.lock().unwrap().as_slice(),
        &[
            ScalarValue::Int(beyond_u128),
            ScalarValue::Int(negative),
            ScalarValue::Int(BigInt::from(usize::MAX)),
            ScalarValue::Int(BigInt::from(u128::MAX)),
        ]
    );
    clear();
}

#[test]
fn bool_values_are_python_integer_metadata_and_scalars() {
    let _test_lock = test_lock();
    clear();

    let metadata_seen = Arc::new(Mutex::new(Vec::new()));
    let metadata_copy = Arc::clone(&metadata_seen);
    monitoring::register_event_listener(Arc::new(move |_, metadata| {
        metadata_copy.lock().unwrap().extend_from_slice(metadata);
    }));
    jax::monitoring::record_event!("bool-metadata", "true" => true, "false" => false);
    assert_eq!(
        metadata_seen.lock().unwrap().as_slice(),
        &[
            ("true".to_owned(), Metadata::Int(BigInt::from(1_i8))),
            ("false".to_owned(), Metadata::Int(BigInt::from(0_i8))),
        ]
    );

    let scalar_seen = Arc::new(Mutex::new(Vec::new()));
    let scalar_copy = Arc::clone(&scalar_seen);
    monitoring::register_scalar_listener(Arc::new(move |_, value, _| {
        scalar_copy.lock().unwrap().push(value);
    }));
    monitoring::record_scalar("true", true);
    monitoring::record_scalar("false", false);
    assert_eq!(
        scalar_seen.lock().unwrap().as_slice(),
        &[
            ScalarValue::Int(BigInt::from(1_i8)),
            ScalarValue::Int(BigInt::from(0_i8)),
        ]
    );
    clear();
}

#[test]
fn duplicate_identity_unregisters_only_the_first_callback() {
    let _test_lock = test_lock();
    clear();
    let calls = Arc::new(Mutex::new(0));
    let count = Arc::clone(&calls);
    let callback: EventListener = Arc::new(move |_, _| *count.lock().unwrap() += 1);
    monitoring::register_event_listener(Arc::clone(&callback));
    monitoring::register_event_listener(Arc::clone(&callback));
    assert_eq!(monitoring::get_event_listeners().len(), 2);
    monitoring::unregister_event_listener(Arc::clone(&callback)).unwrap();
    assert_eq!(monitoring::get_event_listeners().len(), 1);
    monitoring::record_event("duplicate");
    assert_eq!(*calls.lock().unwrap(), 1);
    assert!(monitoring::unregister_event_listener(callback).is_ok());
    assert!(monitoring::unregister_event_listener(Arc::new(|_, _| {})).is_err());
    clear();
}

#[test]
fn getters_are_independent_lists() {
    let _test_lock = test_lock();
    clear();
    let callback: EventListener = Arc::new(|_, _| {});
    monitoring::register_event_listener(Arc::clone(&callback));
    let mut copy = monitoring::get_event_listeners();
    copy.clear();
    assert_eq!(monitoring::get_event_listeners().len(), 1);
    monitoring::unregister_event_listener(callback).unwrap();
    clear();
}

#[test]
fn clear_replaces_three_lists_but_preserves_scalar_listeners_like_upstream() {
    let _test_lock = test_lock();
    clear();
    let event: EventListener = Arc::new(|_, _| {});
    let duration: EventDurationListener = Arc::new(|_, _, _| {});
    let span: EventTimeSpanListener = Arc::new(|_, _, _, _| {});
    let scalar: ScalarListener = Arc::new(|_, _, _| {});
    monitoring::register_event_listener(event);
    monitoring::register_event_duration_secs_listener(duration);
    monitoring::register_event_time_span_listener(span);
    monitoring::register_scalar_listener(Arc::clone(&scalar));

    monitoring::clear_event_listeners();

    assert!(monitoring::get_event_listeners().is_empty());
    assert!(monitoring::get_event_duration_listeners().is_empty());
    assert!(monitoring::get_event_time_span_listeners().is_empty());
    assert_eq!(monitoring::get_scalar_listeners().len(), 1);
    monitoring::unregister_scalar_listener(scalar).unwrap();
}

#[test]
fn callbacks_observe_live_list_mutation_and_clear_replacement() {
    let _test_lock = test_lock();
    clear();
    let calls = Arc::new(Mutex::new(Vec::<&'static str>::new()));
    let second: EventListener = {
        let calls = Arc::clone(&calls);
        Arc::new(move |_, _| calls.lock().unwrap().push("second"))
    };
    let first: EventListener = {
        let calls = Arc::clone(&calls);
        let second = Arc::clone(&second);
        Arc::new(move |_, _| {
            calls.lock().unwrap().push("first");
            monitoring::register_event_listener(second.clone());
        })
    };
    monitoring::register_event_listener(first);
    monitoring::record_event("live");
    assert_eq!(*calls.lock().unwrap(), vec!["first", "second"]);
    clear();
}

#[test]
fn callbacks_can_unregister_during_iteration_and_clear_keeps_old_iteration_live() {
    let _test_lock = test_lock();
    clear();

    let calls = Arc::new(Mutex::new(Vec::<&'static str>::new()));
    let second: EventListener = {
        let calls = Arc::clone(&calls);
        Arc::new(move |_, _| calls.lock().unwrap().push("second"))
    };
    let first: EventListener = {
        let calls = Arc::clone(&calls);
        let second = Arc::clone(&second);
        Arc::new(move |_, _| {
            calls.lock().unwrap().push("first");
            monitoring::unregister_event_listener(Arc::clone(&second)).unwrap();
        })
    };
    monitoring::register_event_listener(first);
    monitoring::register_event_listener(second);
    monitoring::record_event("unregister");
    assert_eq!(*calls.lock().unwrap(), vec!["first"]);

    clear();
    let calls = Arc::new(Mutex::new(Vec::<&'static str>::new()));
    let second: EventListener = {
        let calls = Arc::clone(&calls);
        Arc::new(move |_, _| calls.lock().unwrap().push("second"))
    };
    let first: EventListener = {
        let calls = Arc::clone(&calls);
        Arc::new(move |_, _| {
            calls.lock().unwrap().push("first");
            monitoring::clear_event_listeners();
        })
    };
    monitoring::register_event_listener(first);
    monitoring::register_event_listener(second);
    monitoring::record_event("clear");
    assert_eq!(*calls.lock().unwrap(), vec!["first", "second"]);
    clear();
}

#[test]
fn function_like_macros_use_the_same_core() {
    let _test_lock = test_lock();
    clear();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let copy = Arc::clone(&seen);
    monitoring::register_event_listener(Arc::new(move |event, metadata| {
        copy.lock()
            .unwrap()
            .push((event.to_owned(), metadata.to_vec()));
    }));
    jax::monitoring::record_event!("macro-event", "text" => "value", "number" => 2);
    assert_eq!(
        seen.lock().unwrap().as_slice(),
        &[(
            "macro-event".to_owned(),
            metadata(&[
                ("text", Metadata::from("value")),
                ("number", Metadata::from(2_i64))
            ]),
        )]
    );
    clear();
}

#[test]
fn function_like_monitoring_macros_capture_positionals_before_metadata_once() {
    let _test_lock = test_lock();
    clear();

    let order = Arc::new(Mutex::new(Vec::new()));

    jax::monitoring::record_event!(
        mark_string(&order, "event-with-metadata"),
        mark_string(&order, "event-key") => mark_integer(&order, "event-value"),
    );
    jax::monitoring::record_event_duration_secs!(
        mark_string(&order, "duration-with-metadata"),
        mark_float(&order, "duration"),
        mark_string(&order, "duration-key") => mark_integer(&order, "duration-value"),
    );
    jax::monitoring::record_event_time_span!(
        mark_string(&order, "span-with-metadata"),
        mark_float(&order, "span-start"),
        mark_float(&order, "span-end"),
        mark_string(&order, "span-key") => mark_integer(&order, "span-value"),
    );
    jax::monitoring::record_scalar!(
        mark_string(&order, "scalar-with-metadata"),
        mark_integer(&order, "scalar-value"),
        mark_string(&order, "scalar-key") => mark_integer(&order, "scalar-metadata"),
    );

    jax::monitoring::record_event!(mark_string(&order, "event-without-metadata"));
    jax::monitoring::record_event_duration_secs!(
        mark_string(&order, "duration-without-metadata"),
        mark_float(&order, "duration-without-metadata-value"),
    );
    jax::monitoring::record_event_time_span!(
        mark_string(&order, "span-without-metadata"),
        mark_float(&order, "span-without-metadata-start"),
        mark_float(&order, "span-without-metadata-end"),
    );
    jax::monitoring::record_scalar!(
        mark_string(&order, "scalar-without-metadata"),
        mark_integer(&order, "scalar-without-metadata-value"),
    );

    assert_eq!(
        order.lock().unwrap().as_slice(),
        &[
            "event-with-metadata",
            "event-key",
            "event-value",
            "duration-with-metadata",
            "duration",
            "duration-key",
            "duration-value",
            "span-with-metadata",
            "span-start",
            "span-end",
            "span-key",
            "span-value",
            "scalar-with-metadata",
            "scalar-value",
            "scalar-key",
            "scalar-metadata",
            "event-without-metadata",
            "duration-without-metadata",
            "duration-without-metadata-value",
            "span-without-metadata",
            "span-without-metadata-start",
            "span-without-metadata-end",
            "scalar-without-metadata",
            "scalar-without-metadata-value",
        ]
    );
    clear();
}
