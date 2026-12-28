//! Port checks for `jax/_src/pallas/helpers.py`.

use std::any::Any;
use std::sync::Arc;

use jax::_src::core::{
    AbstractValueRef, CoreIrError, CoreIrValue, ShapedArray, SourceError,
};
use jax::_src::dtypes::DType;
use jax::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
use jax::_src::pallas::helpers::{
    align_down, align_up, empty, empty_like, empty_like_aval, empty_ref_like, kernel, loop_body,
    loop_with_carry, prod_usize, select_ref, when, when_array, with_scoped,
};
use jax::_src::pallas::primitives::check_debug_print_format;

fn source_error(error: CoreIrError) -> SourceError {
    match error {
        CoreIrError::Source(error) => error,
        other => panic!("expected a source error, got {other:?}"),
    }
}

fn aval(shape: &[usize], dtype: DType) -> AbstractValueRef {
    AbstractValueRef::new(ShapedArray::new(
        shape
            .iter()
            .map(|&dim| num_bigint::BigInt::from(dim))
            .collect(),
        dtype,
        false,
    ))
}

fn host(value: &CoreIrValue) -> &NdArrayValue {
    (&**value as &dyn Any)
        .downcast_ref::<NdArrayValue>()
        .expect("host array")
}

#[test]
fn empty_like_uses_shape_and_dtype() {
    let value = empty(&[2, 3], DType::Float32).unwrap();
    assert_eq!(host(&value).shape(), &[2, 3]);
    assert_eq!(host(&value).dtype(), DType::Float32);

    let value = empty_like(&[4], DType::Int32).unwrap();
    assert_eq!(host(&value).shape(), &[4]);
    assert_eq!(host(&value).dtype(), DType::Int32);

    let value = empty_like_aval(&aval(&[2, 2], DType::Float64)).unwrap();
    assert_eq!(host(&value).shape(), &[2, 2]);
    assert_eq!(host(&value).dtype(), DType::Float64);

    // `empty_ref_like` reports the unported allocation primitive.
    let error = empty_ref_like(&aval(&[2], DType::Float32)).unwrap_err();
    assert!(source_error(error)
        .message()
        .contains("needs core.new_ref"));
}

#[test]
fn when_runs_the_body_only_for_true() {
    let mut calls = 0;
    when(true, || calls += 1);
    when(false, || calls += 1);
    assert_eq!(calls, 1);

    let condition = Arc::new(NdArrayValue::from_vec_bool(vec![true])) as CoreIrValue;
    let error = when_array(&condition).unwrap_err();
    assert!(source_error(error)
        .message()
        .contains("needs the tracing context"));
}

#[test]
fn loop_body_visits_lower_plus_index_times_step() {
    let mut seen = Vec::new();
    loop_body(1, 10, 3, |index| seen.push(index)).unwrap();
    assert_eq!(seen, vec![1, 4, 7]);

    // A single iteration and an empty range follow the same trip-count rule.
    let mut seen = Vec::new();
    loop_body(5, 6, 1, |index| seen.push(index)).unwrap();
    assert_eq!(seen, vec![5]);
    let mut seen = Vec::new();
    loop_body(5, 5, 1, |index| seen.push(index)).unwrap();
    assert!(seen.is_empty());

    let total = loop_with_carry(0, 5, 1, 0, |index, carry| carry + index).unwrap();
    assert_eq!(total, 10);

    let indices = loop_with_carry(2, 9, 2, Vec::new(), |index, mut seen| {
        seen.push(index);
        seen
    })
    .unwrap();
    assert_eq!(indices, vec![2, 4, 6, 8]);

    // A zero step reports the source ZeroDivisionError for both forms.
    let error = loop_with_carry(0, 5, 0, 0, |_, carry| carry).unwrap_err();
    assert_eq!(
        source_error(error).class(),
        jax::_src::core::SourceErrorClass::ZeroDivisionError
    );
    let mut seen = Vec::new();
    let error = loop_body(0, 5, 0, |index| seen.push(index)).unwrap_err();
    assert_eq!(
        source_error(error).class(),
        jax::_src::core::SourceErrorClass::ZeroDivisionError
    );
    assert!(seen.is_empty(), "a zero step does not iterate");
}

#[test]
fn pallas_contract_boundaries_preserve_source_errors() {
    let error = loop_body(isize::MIN, isize::MAX, 1, |_| {}).unwrap_err();
    assert_eq!(
        source_error(error).class(),
        jax::_src::core::SourceErrorClass::OverflowError
    );

    assert!(source_error(check_debug_print_format("unmatched }", 0).unwrap_err())
        .message()
        .contains("Single '}' encountered in format string"));
    assert!(source_error(check_debug_print_format("unmatched {", 0).unwrap_err())
        .message()
        .contains("Single '{' encountered in format string"));
}

#[test]
fn select_ref_builds_a_multiref_transform() {
    let idx = Arc::new(NdArrayValue::from_vec_i32(vec![1])) as CoreIrValue;
    let refs = vec![
        Arc::new(NdArrayValue::from_vec_f32(vec![1.0])) as CoreIrValue,
        Arc::new(NdArrayValue::from_vec_f32(vec![2.0])) as CoreIrValue,
    ];
    let selected = select_ref(&idx, refs).unwrap();
    assert!(selected.multiref());
    assert_eq!(selected.transforms().len(), 1);
    assert!(selected.transforms()[0].as_multi_ref().is_some());

    let error = select_ref(&idx, vec![Arc::new(NdArrayValue::from_vec_f32(vec![1.0])) as CoreIrValue])
        .unwrap_err();
    assert!(source_error(error)
        .message()
        .contains("At least two refs are required for pl.select_ref."));
}

#[test]
fn scoped_allocation_and_kernel_report_their_boundaries() {
    assert!(source_error(with_scoped().unwrap_err())
        .message()
        .contains("run_scoped tracing/allocation layer"));
    assert!(source_error(kernel().unwrap_err())
        .message()
        .contains("needs mpmd.mpmd_map"));

    assert_eq!(align_up(5, 4).unwrap(), 8);
    assert_eq!(align_down(5, 4).unwrap(), 4);
    assert_eq!(prod_usize(&[2, 3, 4]), 24);
    let bools = empty_like(&[2], DType::Bool).unwrap();
    let storage = host(&bools).storage();
    assert!(matches!(storage, NdArrayStorage::Bool(values) if values == &[false, false]));
}
