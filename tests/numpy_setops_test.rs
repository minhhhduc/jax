use jax::_src::array::PjrtElement;
use jax::_src::core::CoreIrValue;
use jax::_src::dtypes::DType;
use jax::_src::numpy::lax_numpy as np;
use jax::Array;
use jax::numpy;
use ndarray::{ArrayD, IxDyn};

fn put<T: PjrtElement>(data: &[T], shape: &[usize]) -> CoreIrValue {
    let host = ArrayD::from_shape_vec(IxDyn(shape), data.to_vec()).unwrap();
    np::asarray(jax::device_put_default(host.view()).unwrap()).unwrap()
}

fn arr(shape: &[usize], data: Vec<i32>) -> CoreIrValue {
    put(&data, shape)
}

fn farray(data: Vec<f32>) -> CoreIrValue {
    put(&data, &[data.len()])
}

fn vals<T: PjrtElement>(value: &CoreIrValue) -> Vec<T> {
    Array::from_core(value.clone())
        .unwrap()
        .to_host::<T>()
        .unwrap()
        .iter()
        .copied()
        .collect()
}

fn i32_data(value: &CoreIrValue) -> Vec<i32> {
    vals::<i32>(value)
}

fn f32_data(value: &CoreIrValue) -> Vec<f32> {
    vals::<f32>(value)
}

fn shape_of(value: &CoreIrValue) -> Vec<usize> {
    np::shape(value).unwrap()
}

fn dtype_of(value: &CoreIrValue) -> DType {
    Array::from_core(value.clone()).unwrap().dtype()
}

#[test]
fn unique_values_and_optional_outputs_match_docstrings() {
    let x = arr(&[5], vec![3, 4, 1, 3, 1]);

    let result = numpy::unique(&x, false, false, false, None, true, None, None).unwrap();
    assert_eq!(i32_data(&result.values), vec![1, 3, 4]);
    assert!(result.indices.is_none() && result.inverse.is_none() && result.counts.is_none());

    let result = numpy::unique(&x, true, true, true, None, true, None, None).unwrap();
    assert_eq!(i32_data(&result.values), vec![1, 3, 4]);
    assert_eq!(i32_data(result.indices.as_ref().unwrap()), vec![2, 0, 1]);
    assert_eq!(
        i32_data(result.inverse.as_ref().unwrap()),
        vec![1, 2, 0, 1, 0]
    );
    assert_eq!(i32_data(result.counts.as_ref().unwrap()), vec![2, 2, 1]);

    // size truncates, and fill_value pads.
    let truncated = numpy::unique(&x, false, false, false, None, true, Some(2), None).unwrap();
    assert_eq!(i32_data(&truncated.values), vec![1, 3]);
    let fill = arr(&[], vec![0]);
    let padded = numpy::unique(&x, false, false, false, None, true, Some(5), Some(&fill)).unwrap();
    assert_eq!(i32_data(&padded.values), vec![1, 3, 4, 0, 0]);
}

#[test]
fn unique_along_axis_and_nan_handling() {
    let matrix = arr(&[3, 2], vec![1, 2, 2, 3, 1, 2]);
    let result = numpy::unique(&matrix, true, false, true, Some(0), true, None, None).unwrap();
    assert_eq!(shape_of(&result.values), vec![2, 2]);
    assert_eq!(i32_data(&result.values), vec![1, 2, 2, 3]);
    assert_eq!(i32_data(result.indices.as_ref().unwrap()), vec![0, 1]);
    assert_eq!(i32_data(result.counts.as_ref().unwrap()), vec![2, 1]);

    // NaNs collapse into one entry and sort last when equal_nan is set.
    let with_nan = farray(vec![f32::NAN, 1.0, f32::NAN]);
    let result = numpy::unique(&with_nan, false, false, true, None, true, None, None).unwrap();
    let values = f32_data(&result.values);
    assert_eq!(values.len(), 2);
    assert_eq!(values[0], 1.0);
    assert!(values[1].is_nan());
    assert_eq!(i32_data(result.counts.as_ref().unwrap()), vec![1, 2]);

    // Without equal_nan the NaNs are distinct.
    let result = numpy::unique(&with_nan, false, false, true, None, false, None, None).unwrap();
    assert_eq!(f32_data(&result.values).len(), 3);

    // Empty input yields empty unique values.
    let empty = arr(&[0], vec![]);
    let result = numpy::unique(&empty, false, false, true, None, true, None, None).unwrap();
    assert_eq!(shape_of(&result.values), vec![0]);
    assert!(i32_data(result.counts.as_ref().unwrap()).is_empty());

    // Zero-sized input with a nonzero size requires fill_value.
    assert!(numpy::unique(&empty, false, false, false, None, true, Some(2), None).is_err());
}

#[test]
fn setops_contract_preserves_common_dtype() {
    let ints = arr(&[3], vec![3, 1, 2]);
    let other_ints = arr(&[2], vec![2, 4]);
    let union = numpy::union1d(&ints, &other_ints).unwrap();
    assert_eq!(dtype_of(&union), DType::Int32);
    assert_eq!(i32_data(&union), vec![1, 2, 3, 4]);

    let left = put(&[1.0_f64, 3.0], &[2]);
    let right = put(&[2.0_f64, 3.0], &[2]);
    let diff = numpy::setdiff1d(&left, &right).unwrap();
    assert_eq!(dtype_of(&diff), DType::Float64);
}
