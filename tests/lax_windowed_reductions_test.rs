//! Port checks for `jax/_src/lax/windowed_reductions.py`.

use std::any::Any;
use std::sync::Arc;

use jax::_src::core::{CoreIrValue, SourceError};
use jax::_src::ndarray_host::{NdArrayValue, NdArrayScalar, NdArrayStorage};
use jax::_src::lax::convolution::PaddingSpec;
use jax::_src::lax::windowed_reductions as wr;
use jax::_src::lax::lax;

fn f32_arr(shape: &[usize], data: Vec<f32>) -> CoreIrValue {
    let dims: Vec<isize> = shape.iter().map(|dim| *dim as isize).collect();
    Arc::new(NdArrayValue::from_vec_f32(data).reshape(&dims).unwrap()) as CoreIrValue
}

fn f32_scalar(value: f32) -> CoreIrValue {
    Arc::new(NdArrayValue::scalar(NdArrayScalar::F32(value)).unwrap()) as CoreIrValue
}

fn f32_data(value: &CoreIrValue) -> Vec<f32> {
    let host = (&**value as &dyn Any)
        .downcast_ref::<NdArrayValue>()
        .expect("expected NdArrayValue");
    match host.storage() {
        NdArrayStorage::F32(values) => values.clone(),
        other => panic!("expected f32 storage, got {other:?}"),
    }
}

fn shape_of(value: &CoreIrValue) -> Vec<usize> {
    let host = (&**value as &dyn Any)
        .downcast_ref::<NdArrayValue>()
        .expect("expected NdArrayValue");
    host.shape().to_vec()
}

fn source_error(error: jax::_src::core::CoreIrError) -> SourceError {
    match error {
        jax::_src::core::CoreIrError::Source(error) => error,
        other => panic!("expected a source error, got {other:?}"),
    }
}

#[test]
fn reduce_window_sum_and_choosers_fold_each_window() {
    let operand = f32_arr(&[10], (0..10).map(|value| value as f32).collect());
    let sums = wr::reduce_window_sum(&operand, &[2], &[1], &[(0, 0)], None, None).unwrap();
    assert_eq!(shape_of(&sums), vec![9]);
    assert_eq!(
        f32_data(&sums),
        vec![1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0, 17.0]
    );

    let operand = f32_arr(&[5], vec![3.0, 1.0, 4.0, 1.0, 5.0]);
    let maxima = wr::reduce_window_max(&operand, &[2], &[1], &[(0, 0)], None, None).unwrap();
    assert_eq!(f32_data(&maxima), vec![3.0, 4.0, 4.0, 5.0]);
    let minima = wr::reduce_window_min(&operand, &[2], &[1], &[(0, 0)], None, None).unwrap();
    assert_eq!(f32_data(&minima), vec![1.0, 1.0, 1.0, 1.0]);

    // Explicit low/high padding feeds the identity into clipped windows.
    let operand = f32_arr(&[3], vec![1.0, 2.0, 3.0]);
    let padded = wr::reduce_window_max(&operand, &[2], &[1], &[(1, 1)], None, None).unwrap();
    assert_eq!(f32_data(&padded), vec![1.0, 2.0, 3.0, 3.0]);
}

#[test]
fn reduce_window_dispatches_monoid_fast_paths() {
    let operand = f32_arr(&[10], (0..10).map(|value| value as f32).collect());
    // `lax.add` with the additive identity selects `reduce_window_sum`.
    let out = wr::reduce_window(
        std::slice::from_ref(&operand),
        &[f32_scalar(0.0)],
        &wr::ReduceComputation::Add,
        &[3],
        Some(&[2]),
        &PaddingSpec::Type(lax::PaddingType::Same),
        None,
        None,
    )
    .unwrap();
    assert_eq!(out.len(), 1);
    // `SAME` padding for size 10, window 3, stride 2: (0, 1).
    assert_eq!(f32_data(&out[0]), vec![3.0, 9.0, 15.0, 21.0, 17.0]);

    // `lax.max` with the maximum identity selects `reduce_window_max`.
    let out = wr::reduce_window(
        std::slice::from_ref(&operand),
        &[f32_scalar(f32::NEG_INFINITY)],
        &wr::ReduceComputation::Max,
        &[4],
        Some(&[2]),
        &PaddingSpec::Type(lax::PaddingType::Valid),
        None,
        None,
    )
    .unwrap();
    assert_eq!(f32_data(&out[0]), vec![3.0, 5.0, 7.0, 9.0]);

    // A non-identity init value cannot take the monoid path without a jaxpr.
    let error = wr::reduce_window(
        std::slice::from_ref(&operand),
        &[f32_scalar(1.0)],
        &wr::ReduceComputation::Add,
        &[2],
        None,
        &PaddingSpec::Type(lax::PaddingType::Valid),
        None,
        None,
    )
    .unwrap_err();
    assert!(source_error(error)
        .message()
        .contains("monoid fast path requires a single concrete scalar init_value"));

    // Operand/init arity and emptiness checks.
    let error = wr::reduce_window(
        &[],
        &[],
        &wr::ReduceComputation::Add,
        &[2],
        None,
        &PaddingSpec::Type(lax::PaddingType::Valid),
        None,
        None,
    )
    .unwrap_err();
    assert!(source_error(error)
        .message()
        .contains("reduce_window must have at least one operand."));
}

#[test]
fn reduce_window_shape_tuple_and_common_rule_check_geometry() {
    assert_eq!(
        wr::reduce_window_shape_tuple(&[10], &[3], &[2], &[(0, 1)], None, None).unwrap(),
        vec![5]
    );
    // Base dilation widens the operand, window dilation widens the window:
    // operand 5 -> 9, window 2 -> 3, so 9 - 3 + 1 = 7 windows.
    assert_eq!(
        wr::reduce_window_shape_tuple(&[5], &[2], &[1], &[(0, 0)], Some(&[2]), Some(&[2]))
            .unwrap(),
        vec![7]
    );
    assert!(wr::common_reduce_window_shape_rule(
        &[4, 4],
        &[2],
        &[1],
        &[(0, 0)],
        &[1],
        &[1]
    )
    .is_err());
    let error = wr::common_reduce_window_shape_rule(&[4], &[0], &[1], &[(0, 0)], &[1], &[1])
        .unwrap_err();
    assert!(source_error(error)
        .message()
        .contains("must have every element be strictly positive"));
    let error =
        wr::common_reduce_window_shape_rule(&[4], &[2], &[1], &[(0, 0)], &[1], &[1, 1])
            .unwrap_err();
    assert!(source_error(error)
        .message()
        .contains("inconsistent window_dilation"));
}

#[test]
fn windowed_reduction_abstract_rules_check_dtypes() {
    // `reduce_window_sum` rejects boolean operands (not a number dtype).
    let aval = jax::_src::core::AbstractValueRef::new(jax::_src::core::ShapedArray::new(
        vec![num_bigint::BigInt::from(4)],
        jax::_src::dtypes::DType::Bool,
        false,
    ));
    let int_tuple = |values: &[usize]| {
        Arc::new(jax::_src::tree_util::RustTreeTuple(
            values
                .iter()
                .map(|&value| {
                    Arc::new(num_bigint::BigInt::from(value)) as CoreIrValue
                })
                .collect(),
        )) as CoreIrValue
    };
    let params: jax::_src::core::JaxprParams = Arc::new(std::sync::RwLock::new(
        [
            ("window_dimensions".to_owned(), int_tuple(&[2])),
            ("window_strides".to_owned(), int_tuple(&[1])),
        ]
        .into_iter()
        .collect(),
    ));
    let error = wr::reduce_window_sum_p()
        .as_primitive()
        .expect("concrete primitive")
        .abstract_eval(&[Arc::new(aval) as CoreIrValue], &params)
        .unwrap_err();
    assert!(source_error(error)
        .message()
        .contains("must have a number dtype"));
}
