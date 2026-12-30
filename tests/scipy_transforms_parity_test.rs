//! JAX 0.12.1 scipy.signal, ndimage and fft frontend contracts.
use jax::_src::{
    core::{CoreIrError, CoreIrValue, SourceErrorClass::*},
    ndarray_host::NdArrayStorage,
};
use jax::Array;
use jax::numpy::lax_numpy::{array_from_f32, array_from_i32};
use jax::scipy::{fft, ndimage::map_coordinates_nd as sample, signal};

type Output = Result<CoreIrValue, CoreIrError>;
fn vector(xs: &[f32]) -> CoreIrValue {
    array_from_f32(xs, &[xs.len()]).unwrap()
}
#[track_caller]
fn check(out: Output, shape: &[usize], expected: &[f32]) {
    let a = Array::from_core(out.unwrap()).unwrap().to_host().unwrap();
    assert_eq!(a.shape(), shape);
    assert_eq!(a.storage(), &NdArrayStorage::F32(expected.to_vec()));
}
#[track_caller]
fn error(out: Output, class: jax::_src::core::SourceErrorClass, msg: &str) {
    let CoreIrError::Source(e) = out.unwrap_err() else {
        panic!("expected a source error")
    };
    assert_eq!(e.class, class);
    assert_eq!(e.message, msg);
}

#[test]
fn same_keeps_first_input_length_after_swap() {
    check(
        signal::convolve(&vector(&[2., 1.]), &vector(&[1., 2., 3., 4.]), "same"),
        &[2],
        &[5., 8.],
    );
}
#[test]
fn correlation_reverses_second_input_before_cropping() {
    check(
        signal::correlate(&vector(&[2., 1.]), &vector(&[1., 2., 3., 4.]), "same"),
        &[2],
        &[10., 7.],
    );
}
#[test]
fn direct_modes() {
    let a = vector(&[1., 2., 3.]);
    let b = vector(&[1., -1.]);
    for (mode, y) in [
        ("valid", &[1., 1.][..]),
        ("same", &[1., 1., 1.]),
        ("full", &[1., 1., 1., -3.]),
    ] {
        check(signal::convolve(&a, &b, mode), &[y.len()], y);
    }
}
#[test]
fn matrix_convolution() {
    let x = array_from_f32(&[1., 2., 3., 4.], &[2, 2]).unwrap();
    check(signal::convolve(&x, &x, "valid"), &[1, 1], &[20.]);
}
#[test]
fn valid_requires_comparable_shapes() {
    let a = array_from_f32(&[1., 2.], &[1, 2]).unwrap();
    let b = array_from_f32(&[1., 2.], &[2, 1]).unwrap();
    error(
        signal::convolve(&a, &b, "valid"),
        ValueError,
        "One input must be smaller than the other in every dimension.",
    );
}
#[test]
fn rank_mismatch() {
    error(
        signal::convolve(&vector(&[1.]), &array_from_f32(&[1.], &[]).unwrap(), "full"),
        ValueError,
        "in1 and in2 must have the same number of dimensions",
    );
}
#[test]
fn empty_signal_shapes() {
    error(
        signal::convolve(&vector(&[]), &vector(&[1.]), "same"),
        ValueError,
        "zero-size arrays not supported in convolutions, got shapes (0,) and (1,).",
    );
}
#[test]
fn mode_checked_before_empty_signal() {
    error(
        signal::convolve(&vector(&[]), &vector(&[]), "bad"),
        ValueError,
        "mode must be one of ['full', 'same', 'valid']",
    );
}
#[test]
fn sample_count_precedes_mode_and_order() {
    error(
        sample(&vector(&[1.]), &[], 3, "bad", 0.),
        ValueError,
        "coordinates must be a sequence of length input.ndim, but 0 != 1",
    );
}
#[test]
fn sample_order_diagnostic() {
    error(
        sample(&vector(&[1.]), &[vector(&[0.])], 2, "constant", 0.),
        NotImplementedError,
        "jax.scipy.ndimage.map_coordinates currently requires order<=1",
    );
}
#[test]
fn sample_broadcasts_indices_and_weights() {
    let x = array_from_f32(&[0., 2., 4., 6.], &[2, 2]).unwrap();
    let rows = array_from_f32(&[0., 0.5], &[2, 1]).unwrap();
    check(
        sample(&x, &[rows, vector(&[0., 0.5, 1.])], 1, "nearest", 0.),
        &[2, 3],
        &[0., 1., 2., 2., 3., 4.],
    );
}
#[test]
fn constant_cast_before_integer_interpolation() {
    let x = array_from_i32(&[0], &[1]).unwrap();
    let y = sample(&x, &[vector(&[-0.4])], 1, "constant", 1.9).unwrap();
    assert_eq!(
        Array::from_core(y).unwrap().to_host().unwrap().storage(),
        &NdArrayStorage::I32(vec![0])
    );
}
#[test]
fn sample_rounds_ties_away_from_zero() {
    let x = array_from_i32(&[-1, 0, 1], &[3]).unwrap();
    let y = sample(&x, &[vector(&[0.5, 1.5])], 1, "nearest", 0.).unwrap();
    assert_eq!(
        Array::from_core(y).unwrap().to_host().unwrap().storage(),
        &NdArrayStorage::I32(vec![-1, 1])
    );
}
#[test]
fn sampling_outside_both_edges() {
    for (mode, y) in [
        ("nearest", [1., 3.]),
        ("constant", [9., 9.]),
        ("wrap", [3., 1.]),
        ("mirror", [2., 2.]),
        ("reflect", [1., 3.]),
    ] {
        check(
            sample(&vector(&[1., 2., 3.]), &[vector(&[-0.5, 2.5])], 0, mode, 9.),
            &[2],
            &y,
        );
    }
}
#[test]
fn dct_type_before_norm() {
    error(
        fft::dct(&vector(&[1.]), 1, None, -1, Some("bad")),
        NotImplementedError,
        "Only DCT type 2 is implemented.",
    );
}
#[test]
fn dct_shape_rank() {
    error(
        fft::dctn(&vector(&[1.]), 2, Some(&[1, 1]), None, None),
        ValueError,
        "s must have at most x.ndim (1) elements, got 2",
    );
}
#[test]
fn dct_norm_repr() {
    error(
        fft::dct(&vector(&[1.]), 2, None, -1, Some("forward")),
        ValueError,
        "jax.scipy.fft.dct: norm='forward' is not implemented",
    );
}
#[test]
fn idct_norm_repr() {
    error(
        fft::idct(&vector(&[1.]), 2, None, -1, Some("forward")),
        ValueError,
        "jax.scipy.fft.idct: norm='forward' is not implemented",
    );
}
#[test]
fn dctn_norm_repr() {
    error(
        fft::dctn(&vector(&[1.]), 2, None, None, Some("forward")),
        ValueError,
        "jax.scipy.fft.dctn: norm='forward' is not implemented",
    );
}
#[test]
fn idctn_norm_repr() {
    error(
        fft::idctn(&vector(&[1.]), 2, None, None, Some("forward")),
        ValueError,
        "jax.scipy.fft.idctn: norm='forward' is not implemented",
    );
}

mod spatial {
    use jax::scipy::spatial::transform::Rotation;
    #[test]
    fn zero_quaternion_normalizes_to_nan() {
        let r = Rotation::from_quat([0.; 4]).unwrap();
        assert!(r.quat.into_iter().all(f64::is_nan));
    }
    #[test]
    fn euler_errors() {
        for (seq, msg) in [
            ("yz", "Expected 3 axes, got yz."),
            (
                "xYz",
                "Expected axes from `seq` to be from ['x', 'y', 'z'] or ['X', 'Y', 'Z'], got xYz",
            ),
            ("xxz", "Expected consecutive axes to be different, got xxz"),
        ] {
            assert_eq!(Rotation::identity().as_euler(seq, false).unwrap_err(), msg);
        }
    }
    #[test]
    fn euler_all_axis_orders() {
        let mut failures = Vec::new();
        for axes in [
            "xyz", "xzy", "yxz", "yzx", "zxy", "zyx", "xyx", "xzx", "yxy", "yzy", "zxz", "zyz",
        ] {
            for seq in [axes.to_owned(), axes.to_uppercase()] {
                for degrees in [true, false] {
                    let a = [-23_f64, 31., 47.].map(|x| if degrees { x } else { x.to_radians() });
                    let r = Rotation::from_euler(&seq, &a, degrees).unwrap();
                    let actual = r.as_euler(&seq, degrees).unwrap();
                    if !a.iter().zip(actual).all(|(x, y)| (x - y).abs() < 1e-9) {
                        failures.push((seq.clone(), degrees, actual));
                    }
                }
            }
        }
        assert!(failures.is_empty(), "{failures:?}");
    }
    #[test]
    fn gimbal_lock_sets_third_angle_to_zero() {
        for (seq, mid) in [("xyz", 90.), ("ZYX", -90.), ("zxz", 0.), ("XYX", 180.)] {
            let r = Rotation::from_euler(seq, &[23., mid, 47.], true).unwrap();
            let a = r.as_euler(seq, true).unwrap();
            assert!(a[2].abs() < 1e-9, "{seq} {a:?}");
            let restored = Rotation::from_euler(seq, &a, true).unwrap();
            assert!(r.inv().mul(&restored).magnitude() < 1e-9, "{seq} {a:?}");
        }
    }
    #[test]
    fn opposite_quaternions() {
        for theta in [1e-12, 0.00099, 0.001, 0.00101, 2.9] {
            let r = Rotation::from_rotvec([theta, 0., 0.], false);
            let neg = Rotation::from_quat(r.quat.map(|x| -x)).unwrap();
            assert!((neg.as_rotvec()[0] - theta).abs() < 1e-12);
            assert!((neg.as_mrp()[0] - (theta / 4.).tan()).abs() < 1e-12);
        }
    }
}
