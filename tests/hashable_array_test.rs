//! Tests for `src/_src/hashable_array.rs` (upstream `jax/_src/hashable_array.py`).

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use num_complex::Complex32;

use jax::_src::hashable_array::{HashableArray, array_repr, array_str};
use jax::_src::ndarray_host::NdArrayValue;

fn hash_of<T: Hash>(value: &T) -> u64 {
    let mut hasher = DefaultHasher::new();
    value.hash(&mut hasher);
    hasher.finish()
}

#[test]
fn equality_and_hash_follow_shape_dtype_and_values() {
    let left = HashableArray::new(&NdArrayValue::from_vec_i64(vec![1, 2, 3]));
    let same = HashableArray::new(&NdArrayValue::from_vec_i64(vec![1, 2, 3]));
    let different_values = HashableArray::new(&NdArrayValue::from_vec_i64(vec![1, 2, 4]));
    let different_dtype = HashableArray::new(&NdArrayValue::from_vec_i32(vec![1, 2, 3]));
    let different_shape = HashableArray::new(
        &NdArrayValue::from_vec_i64(vec![1, 2, 3])
            .reshape(&[3, 1])
            .unwrap(),
    );

    assert_eq!(left, same);
    assert_eq!(hash_of(&left), hash_of(&same));
    assert_ne!(left, different_values);
    assert_ne!(left, different_dtype);
    assert_ne!(left, different_shape);
}

#[test]
fn wrapping_copies_the_source_values() {
    let source = NdArrayValue::from_vec_i64(vec![7]);
    let wrapped = HashableArray::new(&source);
    assert_eq!(wrapped.val().shape(), &[1]);
    assert_eq!(wrapped.val().dtype(), jax::_src::dtypes::DType::Int64);
    assert_eq!(
        wrapped.val().to_bigint().unwrap(),
        num_bigint::BigInt::from(7)
    );
}

#[test]
fn repr_and_str_follow_numpy_formatting() {
    let ints = NdArrayValue::from_vec_i64(vec![1, 2]);
    assert_eq!(array_repr(&ints), "array([1, 2])");
    assert_eq!(array_str(&ints), "[1 2]");
    assert_eq!(
        HashableArray::new(&ints).repr(),
        "HashableArray(array([1, 2]))"
    );
    assert_eq!(
        HashableArray::new(&ints).str_value(),
        "HashableArray([1 2])"
    );

    let narrow = NdArrayValue::from_vec_i32(vec![1, 2]);
    assert_eq!(array_repr(&narrow), "array([1, 2], dtype=int32)");

    let floats = NdArrayValue::from_vec_f64(vec![1.0, 0.5]);
    assert_eq!(array_repr(&floats), "array([1., 0.5])");

    let bools = NdArrayValue::from_vec_bool(vec![true, false]);
    assert_eq!(array_repr(&bools), "array([ True, False])");

    let complex = NdArrayValue::from_vec_c64(vec![Complex32::new(1.0, 0.0)]);
    assert_eq!(array_repr(&complex), "array([1.+0.j], dtype=complex64)");

    let matrix = NdArrayValue::from_vec_i64(vec![1, 2, 3, 4])
        .reshape(&[2, 2])
        .unwrap();
    assert_eq!(array_repr(&matrix), "array([[1, 2],\n [3, 4]])");
    assert_eq!(array_str(&matrix), "[[1 2]\n [3 4]]");
}
