use ndarray::Array2;
use num_bigint::BigInt;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use jax::_src::core::SourceErrorClass;
use jax::_src::deprecations::{self, WarningFilter};
use jax::_src::mesh_utils::_enumerate_feasible_logical_axis_assignments;

fn assignment(rows: usize, values: &[i64]) -> Array2<i64> {
    Array2::from_shape_vec((rows, 1), values.to_vec()).unwrap()
}

struct WarningTestGuard {
    _lock: MutexGuard<'static, ()>,
}

impl WarningTestGuard {
    fn new() -> Self {
        let guard = warning_test_lock();
        // Start each warning-sensitive test from the process default. This
        // also makes a rerun after a test panic deterministic.
        deprecations::clear_warning_handler();
        deprecations::reset_warning_filter();
        deprecations::clear_warnings();
        Self { _lock: guard }
    }
}

impl Drop for WarningTestGuard {
    fn drop(&mut self) {
        deprecations::clear_warning_handler();
        deprecations::reset_warning_filter();
        deprecations::clear_warnings();
    }
}

fn warning_test_lock() -> MutexGuard<'static, ()> {
    static WARNING_TEST_LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    WARNING_TEST_LOCK
        .get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn collect_assignments(
    physical_shape: &[usize],
    assignment: &Array2<i64>,
    logical_axis_size: i64,
) -> Vec<Vec<i64>> {
    _enumerate_feasible_logical_axis_assignments(
        physical_shape,
        assignment,
        BigInt::from(logical_axis_size),
    )
    .map(|result| result.unwrap().to_vec())
    .collect()
}

#[test]
fn source_cases_preserve_cardinality_and_cpython_set_order() {
    assert_eq!(
        collect_assignments(&[2, 2, 1], &assignment(3, &[1, 2, 1]), 4),
        Vec::<Vec<i64>>::new()
    );
    assert_eq!(
        collect_assignments(&[12, 4, 4], &assignment(3, &[2, 2, 1]), 6),
        vec![vec![6, 1, 1], vec![3, 2, 1], vec![3, 1, 2]]
    );
    assert_eq!(
        collect_assignments(&[4, 4, 8], &assignment(3, &[2, 2, 2]), 4),
        vec![vec![2, 2, 1], vec![2, 1, 2], vec![1, 2, 2], vec![1, 1, 4]]
    );
}

#[test]
fn repeated_factor_axes_are_deduplicated_by_value() {
    let values = collect_assignments(&[4, 4, 8], &assignment(3, &[2, 2, 2]), 4);
    assert_eq!(values.len(), 4);
    assert!(
        values
            .iter()
            .all(|value| value.iter().product::<i64>() == 4)
    );
}

#[test]
fn cpython_set_resize_and_collision_order_is_preserved() {
    assert_eq!(
        collect_assignments(&[2, 2, 2, 2, 2], &assignment(5, &[1, 1, 1, 1, 1]), 4,),
        vec![
            vec![2, 2, 1, 1, 1],
            vec![1, 1, 2, 1, 2],
            vec![1, 2, 2, 1, 1],
            vec![2, 1, 1, 1, 2],
            vec![1, 1, 1, 2, 2],
            vec![2, 1, 1, 2, 1],
            vec![1, 2, 1, 1, 2],
            vec![1, 1, 2, 2, 1],
            vec![2, 1, 2, 1, 1],
            vec![1, 2, 1, 2, 1],
        ]
    );
}

#[cfg(target_pointer_width = "64")]
#[test]
fn wide_physical_shapes_follow_numpy_float64_promotion() {
    let wide = i64::MAX as usize + 1;
    let one_axis = assignment(1, &[1]);
    let rounded_away = collect_assignments(&[wide], &one_axis, 3);
    assert!(rounded_away.is_empty());

    let mixed = collect_assignments(&[3, wide], &assignment(2, &[1, 1]), 3);
    assert_eq!(mixed, vec![vec![3, 1]]);
}

#[cfg(target_pointer_width = "64")]
#[test]
fn positive_infinity_follows_scalar_remainder_warning_path() {
    // A zero row product makes the promoted wide-shape floor divide produce
    // +inf.  The source helper accepts +inf and enters trial division; under
    // the warning-as-error policy its first scalar remainder warning closes
    // the generator before that source loop can continue indefinitely.
    let _warning_guard = WarningTestGuard::new();
    deprecations::clear_warnings();
    deprecations::set_warning_filter(WarningFilter::Always);
    deprecations::install_warning_handler(Arc::new(|warning| {
        if warning.message == "divide by zero encountered in floor_divide" {
            // Let the vectorized floor-divide warning be delivered first;
            // promote the subsequent scalar-remainder warning to terminate
            // the source-shaped +inf trial loop deterministically.
            deprecations::set_warning_filter(WarningFilter::Error);
        }
    }));
    let wide = i64::MAX as usize + 1;
    let physical_shape = [wide];
    let zero_assignment = assignment(1, &[0]);
    let mut iterator = _enumerate_feasible_logical_axis_assignments(
        &physical_shape,
        &zero_assignment,
        BigInt::from(2_u8),
    );
    let error = iterator.next().unwrap().unwrap_err();
    assert_eq!(error.class, SourceErrorClass::RuntimeWarning);
    assert_eq!(
        error.message,
        "invalid value encountered in scalar remainder"
    );
    assert!(error.cause().is_some());
    assert!(iterator.next().is_none());
    deprecations::clear_warning_handler();
    deprecations::reset_warning_filter();
    deprecations::clear_warnings();
}

#[cfg(target_pointer_width = "64")]
#[test]
fn wide_zero_zero_reports_invalid_floor_divide_status() {
    let _warning_guard = WarningTestGuard::new();
    deprecations::clear_warnings();
    deprecations::set_warning_filter(WarningFilter::Always);
    let wide = i64::MAX as usize + 1;
    let physical_shape = [0_usize, wide];
    let zero_assignment = assignment(2, &[0, 0]);
    let mut iterator = _enumerate_feasible_logical_axis_assignments(
        &physical_shape,
        &zero_assignment,
        BigInt::from(2_u8),
    );
    assert_eq!(
        iterator.next().unwrap().unwrap_err().class,
        SourceErrorClass::AssertionError
    );
    let warnings = deprecations::take_warnings();
    deprecations::reset_warning_filter();
    deprecations::clear_warnings();
    assert!(
        warnings
            .iter()
            .any(|warning| { warning.message == "divide by zero encountered in floor_divide" })
    );
    assert!(
        warnings
            .iter()
            .any(|warning| { warning.message == "invalid value encountered in floor_divide" })
    );
}

#[test]
fn factorization_and_errors_are_lazy_and_close_the_iterator() {
    let _warning_guard = WarningTestGuard::new();
    let zero_assignment = assignment(1, &[0]);
    let mut iterator =
        _enumerate_feasible_logical_axis_assignments(&[2], &zero_assignment, BigInt::from(2_u8));
    let error = iterator.next().unwrap().unwrap_err();
    assert_eq!(error.class, SourceErrorClass::AssertionError);
    assert!(iterator.next().is_none());

    let valid_assignment = assignment(1, &[1]);
    let mut invalid_logical_size =
        _enumerate_feasible_logical_axis_assignments(&[2], &valid_assignment, BigInt::from(0_u8));
    assert_eq!(
        invalid_logical_size.next().unwrap().unwrap_err().class,
        SourceErrorClass::AssertionError
    );
    assert!(invalid_logical_size.next().is_none());
}

#[test]
fn floor_divide_warning_delivery_precedes_factorization() {
    let _warning_guard = WarningTestGuard::new();
    deprecations::clear_warnings();
    deprecations::set_warning_filter(WarningFilter::Always);
    let zero_assignment = assignment(1, &[0]);
    let mut iterator =
        _enumerate_feasible_logical_axis_assignments(&[2], &zero_assignment, BigInt::from(2_u8));
    assert_eq!(
        iterator.next().unwrap().unwrap_err().class,
        SourceErrorClass::AssertionError
    );
    let warnings = deprecations::take_warnings();
    deprecations::reset_warning_filter();
    assert!(warnings.iter().any(|warning| {
        warning.category == "RuntimeWarning"
            && warning.message == "divide by zero encountered in floor_divide"
    }));

    deprecations::set_warning_filter(WarningFilter::Error);
    let mut promoted =
        _enumerate_feasible_logical_axis_assignments(&[2], &zero_assignment, BigInt::from(2_u8));
    let error = promoted.next().unwrap().unwrap_err();
    assert_eq!(error.class, SourceErrorClass::RuntimeWarning);
    assert_eq!(error.message, "divide by zero encountered in floor_divide");
    assert!(promoted.next().is_none());
    deprecations::reset_warning_filter();
    deprecations::clear_warnings();
}

#[test]
fn each_yield_is_a_fresh_int64_array() {
    let assignment = assignment(3, &[2, 2, 2]);
    let mut iterator =
        _enumerate_feasible_logical_axis_assignments(&[4, 4, 8], &assignment, BigInt::from(4_u8));
    let first = iterator.next().unwrap().unwrap();
    let second = iterator.next().unwrap().unwrap();
    assert_ne!(first.as_ptr(), second.as_ptr());
}

#[test]
fn root_and_facade_macros_evaluate_each_input_once() {
    let mut calls = 0;
    let root_shape = vec![2_usize, 2, 1];
    let root_assignment = assignment(3, &[1, 2, 1]);
    let root_values = jax::_enumerate_feasible_logical_axis_assignments!(
        {
            calls += 1;
            &root_shape
        },
        {
            calls += 1;
            &root_assignment
        },
        {
            calls += 1;
            BigInt::from(4_u8)
        },
    )
    .collect::<Result<Vec<_>, _>>()
    .unwrap();
    assert_eq!(calls, 3);
    assert!(root_values.is_empty());

    let facade_shape = vec![12_usize, 4, 4];
    let facade_assignment = assignment(3, &[2, 2, 1]);
    let facade_values =
        jax::macros::_src::mesh_utils::_enumerate_feasible_logical_axis_assignments!(
            {
                calls += 1;
                &facade_shape
            },
            {
                calls += 1;
                &facade_assignment
            },
            {
                calls += 1;
                BigInt::from(6_u8)
            },
        )
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    assert_eq!(calls, 6);
    assert_eq!(facade_values.len(), 3);
}

#[test]
fn root_macro_retains_borrowed_inputs_for_later_iterator_use() {
    let physical_shape = vec![12_usize, 4, 4];
    let assignment = assignment(3, &[2, 2, 1]);
    let mut iterator = jax::_enumerate_feasible_logical_axis_assignments!(
        &physical_shape,
        &assignment,
        BigInt::from(6_u8),
    );

    assert_eq!(iterator.next().unwrap().unwrap().to_vec(), vec![6, 1, 1]);
    assert_eq!(iterator.next().unwrap().unwrap().to_vec(), vec![3, 2, 1]);
}
