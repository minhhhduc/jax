//! JAX 0.12.1 array creation, indexing and update contracts (inplace=False).
use jax::Array;
use jax::_src::{
    array::PjrtElement,
    core::{CoreIrError, CoreIrValue, SourceErrorClass},
    dtypes::DType,
    numpy::{array_creation as create, indexing as ix, lax_numpy as np},
};
use ndarray::{ArrayD, IxDyn};
type Output = Result<CoreIrValue, CoreIrError>;
fn put<T: PjrtElement>(v: &[T], shape: &[usize]) -> CoreIrValue {
    let host = ArrayD::from_shape_vec(IxDyn(shape), v.to_vec()).unwrap();
    np::asarray(jax::device_put_default(host.view()).unwrap()).unwrap()
}
fn ints(v: &[i32]) -> CoreIrValue {
    np::asarray(v).unwrap()
}
fn matrix() -> CoreIrValue {
    put(&[1_i32, 2, 3, 4, 5, 6], &[2, 3])
}
#[track_caller]
fn check<T: PjrtElement + PartialEq + std::fmt::Debug>(
    out: Output,
    shape: &[usize],
    expected: &[T],
) {
    let h = Array::from_core(out.unwrap()).unwrap().to_host::<T>().unwrap();
    assert_eq!(h.shape(), shape);
    assert_eq!(h.iter().copied().collect::<Vec<T>>(), expected);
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
    check(create::full_like(&matrix(), 1.75_f32), &[2, 3], &[1_i32; 6]);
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
                    let a = Array::from_core(y.unwrap()).unwrap();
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
        &[true; 6],
    );
    check(
        create::zeros_like(&matrix(), Some(DType::Float32)),
        &[2, 3],
        &[0.0_f32; 6],
    );
}
#[test]
fn identity_integer_matrix() {
    check(create::identity(2, DType::Int32), &[2, 2], &[1_i32, 0, 0, 1]);
}
#[test]
fn reversed_arange_stops_before_limit() {
    check(create::arange(3., -1., -1.), &[4], &[3.0_f32, 2., 1., 0.]);
    check::<f32>(create::arange(3., -1., 1.), &[0], &[]);
}
#[test]
fn linspace_endpoint_and_singleton() {
    check(
        create::linspace(1., 5., 4, false, DType::Float32),
        &[4],
        &[1.0_f32, 2., 3., 4.],
    );
    for end in [false, true] {
        check(
            create::linspace(2., 7., 1, end, DType::Float32),
            &[1],
            &[2.0_f32],
        );
        check::<f32>(create::linspace(2., 7., 0, end, DType::Float32), &[0], &[]);
    }
}
#[test]
fn logspace_base_and_endpoint() {
    check(
        create::logspace(0., 4., 4, 2., false, DType::Float32),
        &[4],
        &[1.0_f32, 2., 4., 8.],
    );
}
#[test]
fn geomspace_negative_interval() {
    check(
        create::geomspace(-1., -100., 3, true, DType::Float32),
        &[3],
        &[-1.0_f32, -10., -100.],
    );
}
#[test]
fn geomspace_opposite_signs_real_domain() {
    let x = create::geomspace(1., -1., 3, true, DType::Float32).unwrap();
    let v = Array::from_core(x).unwrap().as_f32_vec().unwrap();
    assert!(v[1].is_nan());
}
#[test]
fn scalar_nonzero_rejected() {
    error(
        ix::nonzero(&np::scalar_i32_val(1).unwrap(), None, None).unwrap_err(),
        "Calling nonzero on 0d arrays is not allowed. Use jnp.atleast_1d(scalar).nonzero() instead.",
    );
}
#[test]
fn scalar_argwhere_retains_count() {
    for i in [0, 1] {
        check::<i32>(ix::argwhere(&np::scalar_i32_val(i).unwrap()), &[i as usize, 0], &[]);
    }
}
#[test]
fn nonzero_pads_each_axis() {
    let x = put(&[0_i32, 1, 1, 0], &[2, 2]);
    let v = ix::nonzero(&x, Some(3), Some(-1)).unwrap();
    assert_eq!(v.len(), 2);
    check(Ok(v[0].clone()), &[3], &[0_i32, 1, -1]);
    check(Ok(v[1].clone()), &[3], &[1_i32, 0, -1]);
}
#[test]
fn diff_order_zero_ignores_extensions() {
    check(
        ix::diff(&ints(&[2, 4]), 0, 0, Some(&ints(&[1])), Some(&ints(&[9]))),
        &[2],
        &[2_i32, 4],
    );
}
#[test]
fn diff_repeated_past_extent() {
    for n in [2, 3, 4] {
        check::<i32>(ix::diff(&ints(&[1, 3]), n, -1, None, None), &[0], &[]);
    }
}
#[test]
fn diff_broadcasts_scalar_prepend() {
    check(
        ix::diff(&matrix(), 1, 1, Some(&np::scalar_i32_val(0).unwrap()), None),
        &[2, 3],
        &[1_i32, 1, 1, 4, 1, 1],
    );
}
#[test]
fn diff_boolean_compares_neighbors() {
    let x = np::asarray(&[true, false, false, true][..]).unwrap();
    check(ix::diff(&x, 1, 0, None, None), &[3], &[true, false, true]);
}
#[test]
fn diff_unsigned_wraps() {
    let x = put(&[1_u8, 0], &[2]);
    check(ix::diff(&x, 1, 0, None, None), &[1], &[255_u8]);
}
#[test]
fn roll_flattens_before_restoring_shape() {
    check(
        ix::roll(&matrix(), &[1], None),
        &[2, 3],
        &[6_i32, 1, 2, 3, 4, 5],
    );
}
#[test]
fn roll_scalar() {
    check(ix::roll(&np::scalar_i32_val(1).unwrap(), &[1], None), &[], &[1_i32]);
}
#[test]
fn roll_broadcasts_one_shift_to_both_axes() {
    check(
        ix::roll(&matrix(), &[1], Some(&[0, 1])),
        &[2, 3],
        &[6_i32, 4, 5, 3, 1, 2],
    );
}
#[test]
fn flip_all_and_last() {
    check(
        ix::flip(&matrix(), None),
        &[2, 3],
        &[6_i32, 5, 4, 3, 2, 1],
    );
    check(
        ix::flip(&matrix(), Some(&[-1])),
        &[2, 3],
        &[3_i32, 2, 1, 6, 5, 4],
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
        &[8_i32, 7],
    );
}
#[test]
fn take_broadcast_and_fill() {
    let idx = put(&[-1_i32, 0, 4], &[1, 3]);
    check(
        ix::take_along_axis(
            &matrix(),
            &idx,
            Some(1),
            true,
            "fill",
            Some(&np::scalar_i32_val(-9).unwrap()),
        ),
        &[2, 3],
        &[3_i32, 1, -9, 6, 4, -9],
    );
}
#[test]
fn put_empty_values_precede_mode() {
    check(
        ix::put(&ints(&[1]), &[0], &ints(&[]), "raise"),
        &[1],
        &[1_i32],
    );
}
#[test]
fn put_wrap_and_clip() {
    for (mode, v) in [("clip", [4_i32, 2, 5]), ("wrap", [1_i32, 5, 4])] {
        check(
            ix::put(&ints(&[1, 2, 3]), &[-1, 4], &ints(&[4, 5]), mode),
            &[3],
            &v,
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
        &[5_i32, 2, 6, 5],
    );
}
#[test]
fn put_along_axis_broadcasts_values_by_row() {
    let idx = put(&[0_i32, 1, 1, 2], &[2, 2]);
    let vals = put(&[8_i32, 9], &[2, 1]);
    check(
        ix::put_along_axis(&matrix(), &idx, &vals, 1),
        &[2, 3],
        &[8_i32, 8, 3, 4, 9, 9],
    );
}
#[test]
fn put_along_axis_rejects_unbroadcastable_values() {
    error(
        ix::put_along_axis(&ints(&[1, 2]), &ints(&[0, 1]), &ints(&[4, 5, 6]), 0).unwrap_err(),
        "put_along_axis argument 'values' must be broadcastable to 'indices'. Got values.shape=(3,) and indices.shape=(2,).",
    );
}
