//! Tests for `src/_src/hashable_array.rs` (upstream `jax/_src/hashable_array.py`).

use std::collections::HashSet;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use ndarray::{ArrayD, Axis, IxDyn, Slice};
use num_complex::Complex32;

use jax::_src::hashable_array::{Element, HashableArray, array_repr, array_str};

fn hash_of<T: Hash>(value: &T) -> u64 {
    let mut hasher = DefaultHasher::new();
    value.hash(&mut hasher);
    hasher.finish()
}

fn vector<T>(values: Vec<T>) -> ArrayD<T> {
    let len = values.len();
    ArrayD::from_shape_vec(IxDyn(&[len]), values).unwrap()
}

fn matrix<T>(values: Vec<T>) -> ArrayD<T> {
    ArrayD::from_shape_vec(IxDyn(&[2, 2]), values).unwrap()
}

#[test]
fn equality_and_hash_follow_shape_dtype_and_values() {
    let left = HashableArray::new(vector(vec![1i64, 2, 3]).view());
    let same = HashableArray::new(vector(vec![1i64, 2, 3]).view());
    let different_values = HashableArray::new(vector(vec![1i64, 2, 4]).view());
    let different_dtype = HashableArray::new(vector(vec![1i32, 2, 3]).view());
    let different_shape = HashableArray::new(
        ArrayD::from_shape_vec(IxDyn(&[3, 1]), vec![1i64, 2, 3])
            .unwrap()
            .view(),
    );

    assert_eq!(left, same);
    assert_eq!(hash_of(&left), hash_of(&same));
    assert_ne!(left, different_values);
    assert_ne!(left, different_dtype);
    assert_ne!(different_dtype, left);
    assert_ne!(hash_of(&left), hash_of(&different_dtype));
    assert_ne!(left, different_shape);
}

#[test]
fn wrapping_copies_the_source_values() {
    let mut source = vector(vec![7i64]);
    let wrapped = HashableArray::new(source.view());
    source.as_slice_mut().unwrap()[0] = 9;

    assert_eq!(wrapped.val().shape(), &[1]);
    assert_eq!(<i64 as Element>::DTYPE, jax::_src::dtypes::DType::Int64);
    assert_eq!(wrapped.val().as_slice(), Some(&[7i64][..]));
    assert_eq!(wrapped.repr(), "HashableArray(array([7]))");
}

#[test]
fn wrapping_nonstandard_layouts_copies_in_c_order() {
    let base = matrix(vec![1i64, 2, 3, 4]);
    let transposed = HashableArray::new(base.t());
    let logical_copy = HashableArray::new(matrix(vec![1i64, 3, 2, 4]).view());

    assert!(transposed.val().is_standard_layout());
    assert_eq!(transposed.val().as_slice(), Some(&[1i64, 3, 2, 4][..]));
    assert_eq!(transposed, logical_copy);
    assert_eq!(hash_of(&transposed), hash_of(&logical_copy));
    assert_eq!(
        transposed.repr(),
        "HashableArray(array([[1, 3],\n [2, 4]]))"
    );

    let mut flipped_view = base.view();
    flipped_view.invert_axis(Axis(0));
    let flipped = HashableArray::new(flipped_view);
    let expected_flipped = HashableArray::new(matrix(vec![3i64, 4, 1, 2]).view());

    assert!(flipped.val().is_standard_layout());
    assert_eq!(flipped.val().as_slice(), Some(&[3i64, 4, 1, 2][..]));
    assert_eq!(flipped, expected_flipped);
    assert_eq!(hash_of(&flipped), hash_of(&expected_flipped));

    let dense = vector(vec![10i64, 20, 30, 40]);
    let strided = HashableArray::new(dense.slice_axis(Axis(0), Slice::new(0, None, 2)));
    let expected_strided = HashableArray::new(vector(vec![10i64, 30]).view());

    assert!(strided.val().is_standard_layout());
    assert_eq!(strided, expected_strided);
    assert_eq!(hash_of(&strided), hash_of(&expected_strided));
}

#[test]
fn nan_values_are_unequal_but_hash_alike() {
    let nan = vector(vec![f64::NAN]);
    let left = HashableArray::new(nan.view());
    let right = HashableArray::new(nan.view());
    let f32_nan = HashableArray::new(vector(vec![f32::NAN]).view());

    assert_ne!(left, right);
    assert_ne!(left, f32_nan);
    assert_eq!(hash_of(&left), hash_of(&right));
}

#[test]
fn integer_hashable_arrays_implement_eq_for_hash_collections() {
    let mut set = HashSet::new();
    let first = HashableArray::new(vector(vec![1i64, 2]).view());
    let duplicate = HashableArray::new(vector(vec![1i64, 2]).view());
    set.insert(first);
    assert!(set.contains(&duplicate));
}

#[test]
fn repr_and_str_follow_numpy_formatting() {
    let ints = vector(vec![1i64, 2]);
    assert_eq!(array_repr(ints.view()), "array([1, 2])");
    assert_eq!(array_str(ints.view()), "[1 2]");
    assert_eq!(
        HashableArray::new(ints.view()).repr(),
        "HashableArray(array([1, 2]))"
    );
    assert_eq!(
        HashableArray::new(ints.view()).str_value(),
        "HashableArray([1 2])"
    );

    let narrow = vector(vec![1i32, 2]);
    assert_eq!(array_repr(narrow.view()), "array([1, 2], dtype=int32)");

    let floats = vector(vec![1.0_f64, 0.5]);
    assert_eq!(array_repr(floats.view()), "array([1., 0.5])");

    let bools = vector(vec![true, false]);
    assert_eq!(array_repr(bools.view()), "array([ True, False])");

    let complex = vector(vec![Complex32::new(1.0, 0.0)]);
    assert_eq!(
        array_repr(complex.view()),
        "array([1.+0.j], dtype=complex64)"
    );

    let matrix = matrix(vec![1i64, 2, 3, 4]);
    assert_eq!(array_repr(matrix.view()), "array([[1, 2],\n [3, 4]])");
    assert_eq!(array_str(matrix.view()), "[[1 2]\n [3 4]]");
}
