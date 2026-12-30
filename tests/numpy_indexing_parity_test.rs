//! JAX 0.12.1 array creation, indexing and update contracts (inplace=False).
use jax::_src::{
    core::{CoreIrError, CoreIrValue, SourceErrorClass},
    dtypes::DType,
    ndarray_host::{NdArrayValue, NdArrayScalar, NdArrayStorage as S},
    numpy::{array_creation as create, indexing as ix, lax_numpy as np},
};
use jax::Array;
use std::sync::Arc;
type Output = Result<CoreIrValue, CoreIrError>;
fn ints(v: &[i32]) -> CoreIrValue {
    np::array_from_i32(v, &[v.len()]).unwrap()
}
fn matrix() -> CoreIrValue {
    np::array_from_i32(&[1, 2, 3, 4, 5, 6], &[2, 3]).unwrap()
}
#[track_caller]
fn check(out: Output, shape: &[usize], expected: S) {
    let h = Array::from_core(out.unwrap()).unwrap().to_host().unwrap();
    assert_eq!(h.shape(), shape);
    assert_eq!(h.storage(), &expected);
}
#[track_caller]
fn error(e: CoreIrError, msg: &str) {
    let CoreIrError::Source(e) = e else {
        panic!("expected a source error")
    };
    assert_eq!(e.class, SourceErrorClass::ValueError);
    assert_eq!(e.message, msg);
}
#[test]
fn full_like_uses_prototype_dtype() {
    check(
        create::full_like(&matrix(), NdArrayScalar::F32(1.75)),
        &[2, 3],
        S::I32(vec![1; 6]),
    );
}
// JAX 0.12.1 leaves empty buffer contents backend-dependent.
macro_rules! creation {
    ($name:ident, $dtype:ident) => {
        #[test]
        fn $name() {
            let dtype = DType::$dtype;
            for shape in [&[][..], &[2, 3], &[2, 0, 3]] {
                let x = create::zeros(shape, dtype).unwrap();
                for y in [
                    Ok(x.clone()),
                    create::empty(shape, dtype),
                    create::zeros_like(&x, None),
                    create::empty_like(&x, None),
                    create::ones(shape, dtype),
                    create::ones_like(&x, None),
                ] {
                    let a = Array::from_core(y.unwrap()).unwrap().to_host().unwrap();
                    assert_eq!(a.shape(), shape);
                    assert_eq!(a.dtype(), dtype);
                }
            }
        }
    };
}
creation!(boolean, Bool);
creation!(int8, Int8);
creation!(int16, Int16);
creation!(int32, Int32);
creation!(uint8, Uint8);
creation!(uint16, Uint16);
creation!(uint32, Uint32);
creation!(float32, Float32);
creation!(complex64, Complex64);
#[test]
fn like_dtype_override() {
    check(
        create::ones_like(&matrix(), Some(DType::Bool)),
        &[2, 3],
        S::Bool(vec![true; 6]),
    );
    check(
        create::zeros_like(&matrix(), Some(DType::Float32)),
        &[2, 3],
        S::F32(vec![0.; 6]),
    );
}
#[test]
fn identity_integer_matrix() {
    check(
        create::identity(2, DType::Int32),
        &[2, 2],
        S::I32(vec![1, 0, 0, 1]),
    );
}
#[test]
fn reversed_arange_stops_before_limit() {
    check(
        create::arange(3., -1., -1.),
        &[4],
        S::F32(vec![3., 2., 1., 0.]),
    );
    check(create::arange(3., -1., 1.), &[0], S::F32(vec![]));
}
#[test]
fn linspace_endpoint_and_singleton() {
    check(
        create::linspace(1., 5., 4, false, DType::Float32),
        &[4],
        S::F32(vec![1., 2., 3., 4.]),
    );
    for end in [false, true] {
        check(
            create::linspace(2., 7., 1, end, DType::Float32),
            &[1],
            S::F32(vec![2.]),
        );
        check(
            create::linspace(2., 7., 0, end, DType::Float32),
            &[0],
            S::F32(vec![]),
        );
    }
}
#[test]
fn logspace_base_and_endpoint() {
    check(
        create::logspace(0., 4., 4, 2., false, DType::Float32),
        &[4],
        S::F32(vec![1., 2., 4., 8.]),
    );
}
#[test]
fn geomspace_negative_interval() {
    check(
        create::geomspace(-1., -100., 3, true, DType::Float32),
        &[3],
        S::F32(vec![-1., -10., -100.]),
    );
}
#[test]
fn geomspace_opposite_signs_real_domain() {
    let x = create::geomspace(1., -1., 3, true, DType::Float32).unwrap();
    let h = Array::from_core(x).unwrap().to_host().unwrap();
    let S::F32(v) = h.storage() else {
        panic!("expected float32")
    };
    assert!(v[1].is_nan());
}
#[test]
fn scalar_nonzero_rejected() {
    error(
        ix::nonzero(&np::scalar_i32_val(1), None, None).unwrap_err(),
        "Calling nonzero on 0d arrays is not allowed. Use jnp.atleast_1d(scalar).nonzero() instead.",
    );
}
#[test]
fn scalar_argwhere_retains_count() {
    for i in [0, 1] {
        check(
            ix::argwhere(&np::scalar_i32_val(i)),
            &[i as usize, 0],
            S::I32(vec![]),
        );
    }
}
#[test]
fn nonzero_pads_each_axis() {
    let x = np::array_from_i32(&[0, 1, 1, 0], &[2, 2]).unwrap();
    let v = ix::nonzero(&x, Some(3), Some(-1)).unwrap();
    assert_eq!(v.len(), 2);
    check(Ok(v[0].clone()), &[3], S::I32(vec![0, 1, -1]));
    check(Ok(v[1].clone()), &[3], S::I32(vec![1, 0, -1]));
}
#[test]
fn diff_order_zero_ignores_extensions() {
    check(
        ix::diff(&ints(&[2, 4]), 0, 0, Some(&ints(&[1])), Some(&ints(&[9]))),
        &[2],
        S::I32(vec![2, 4]),
    );
}
#[test]
fn diff_repeated_past_extent() {
    for n in [2, 3, 4] {
        check(
            ix::diff(&ints(&[1, 3]), n, -1, None, None),
            &[0],
            S::I32(vec![]),
        );
    }
}
#[test]
fn diff_broadcasts_scalar_prepend() {
    check(
        ix::diff(&matrix(), 1, 1, Some(&np::scalar_i32_val(0)), None),
        &[2, 3],
        S::I32(vec![1, 1, 1, 4, 1, 1]),
    );
}
#[test]
fn diff_boolean_compares_neighbors() {
    let x: CoreIrValue = Arc::new(NdArrayValue::from_vec_bool(vec![true, false, false, true]));
    check(
        ix::diff(&x, 1, 0, None, None),
        &[3],
        S::Bool(vec![true, false, true]),
    );
}
#[test]
fn diff_unsigned_wraps() {
    let x: CoreIrValue = Arc::new(NdArrayValue::from_vec_u8(vec![1, 0]));
    check(ix::diff(&x, 1, 0, None, None), &[1], S::U8(vec![255]));
}
#[test]
fn roll_flattens_before_restoring_shape() {
    check(
        ix::roll(&matrix(), &[1], None),
        &[2, 3],
        S::I32(vec![6, 1, 2, 3, 4, 5]),
    );
}
#[test]
fn roll_scalar() {
    check(
        ix::roll(&np::scalar_i32_val(1), &[1], None),
        &[],
        S::I32(vec![1]),
    );
}
#[test]
fn roll_broadcasts_one_shift_to_both_axes() {
    check(
        ix::roll(&matrix(), &[1], Some(&[0, 1])),
        &[2, 3],
        S::I32(vec![6, 4, 5, 3, 1, 2]),
    );
}
#[test]
fn flip_all_and_last() {
    check(
        ix::flip(&matrix(), None),
        &[2, 3],
        S::I32(vec![6, 5, 4, 3, 2, 1]),
    );
    check(
        ix::flip(&matrix(), Some(&[-1])),
        &[2, 3],
        S::I32(vec![3, 2, 1, 6, 5, 4]),
    );
}
#[test]
fn take_one_hot() {
    check(
        ix::take_along_axis(
            &ints(&[7, 8]),
            &ints(&[1, 0]),
            Some(0),
            true,
            "one_hot",
            None,
        ),
        &[2],
        S::I32(vec![8, 7]),
    );
}
#[test]
fn take_broadcast_and_fill() {
    let idx = np::array_from_i32(&[-1, 0, 4], &[1, 3]).unwrap();
    check(
        ix::take_along_axis(
            &matrix(),
            &idx,
            Some(1),
            true,
            "fill",
            Some(&np::scalar_i32_val(-9)),
        ),
        &[2, 3],
        S::I32(vec![3, 1, -9, 6, 4, -9]),
    );
}
#[test]
fn put_empty_values_precede_mode() {
    check(
        ix::put(&ints(&[1]), &[0], &ints(&[]), "raise"),
        &[1],
        S::I32(vec![1]),
    );
}
#[test]
fn put_wrap_and_clip() {
    for (mode, v) in [("clip", vec![4, 2, 5]), ("wrap", vec![1, 5, 4])] {
        check(
            ix::put(&ints(&[1, 2, 3]), &[-1, 4], &ints(&[4, 5]), mode),
            &[3],
            S::I32(v),
        );
    }
}
#[test]
fn place_empty_values() {
    error(
        ix::place(&ints(&[1]), &ints(&[1]), &ints(&[])).unwrap_err(),
        "Cannot place values from an empty array",
    );
}
#[test]
fn place_wrong_mask_size() {
    error(
        ix::place(&ints(&[1]), &ints(&[]), &ints(&[2])).unwrap_err(),
        "place: arr and mask must be the same size",
    );
}
#[test]
fn place_repeats_replacements() {
    check(
        ix::place(&ints(&[1, 2, 3, 4]), &ints(&[1, 0, 1, 1]), &ints(&[5, 6])),
        &[4],
        S::I32(vec![5, 2, 6, 5]),
    );
}
#[test]
fn put_along_axis_broadcasts_values_by_row() {
    let idx = np::array_from_i32(&[0, 1, 1, 2], &[2, 2]).unwrap();
    let vals = np::array_from_i32(&[8, 9], &[2, 1]).unwrap();
    check(
        ix::put_along_axis(&matrix(), &idx, &vals, 1),
        &[2, 3],
        S::I32(vec![8, 8, 3, 4, 9, 9]),
    );
}
#[test]
fn put_along_axis_rejects_unbroadcastable_values() {
    error(
        ix::put_along_axis(&ints(&[1, 2]), &ints(&[0, 1]), &ints(&[4, 5, 6]), 0).unwrap_err(),
        "put_along_axis argument 'values' must be broadcastable to 'indices'. Got values.shape=(3,) and indices.shape=(2,).",
    );
}
