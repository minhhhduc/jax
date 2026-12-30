//! Recorded from JAX f89b64d60e with jaxlib 0.12.1 on CPU, x64 disabled.
//! JAX numpy.fft contracts for the last axis and explicit transform lengths.
use jax::Array;
use jax::_src::{
    array::PjrtElement,
    core::{CoreIrError, CoreIrValue, SourceErrorClass},
};
use jax::numpy::{fft, lax_numpy as np};
use ndarray::{ArrayD, IxDyn};
use num_complex::Complex32;

fn put<T: PjrtElement>(xs: &[T], shape: &[usize]) -> CoreIrValue {
    let host = ArrayD::from_shape_vec(IxDyn(shape), xs.to_vec()).unwrap();
    np::asarray(jax::device_put_default(host.view()).unwrap()).unwrap()
}
fn vector(xs: &[f32]) -> CoreIrValue {
    np::asarray(xs).unwrap()
}
fn complex() -> CoreIrValue {
    put(&[Complex32::new(1., 1.)], &[1])
}
fn to_host<T: PjrtElement>(val: CoreIrValue) -> ArrayD<T> {
    Array::from_core(val).unwrap().to_host::<T>().unwrap()
}
#[track_caller]
fn diagnostic(result: Result<CoreIrValue, CoreIrError>, message: &str) {
    let CoreIrError::Source(e) = result.unwrap_err() else {
        panic!("expected a source error")
    };
    assert_eq!(e.class, SourceErrorClass::ValueError);
    assert_eq!(e.message, message);
}
macro_rules! lengths {
    ($name:ident) => {
        #[test]
        fn $name() {
            diagnostic(
                fft::$name(&vector(&[1.]), Some(0), "backward"),
                "Shape should be positive.",
            );
        }
    };
}
lengths!(fft);
lengths!(ifft);
lengths!(rfft);
lengths!(irfft);
#[test]
fn rfft_length_checked_before_dtype() {
    diagnostic(
        fft::rfft(&complex(), Some(0), "backward"),
        "Shape should be positive.",
    );
}
#[test]
fn rfft_complex_diagnostic() {
    diagnostic(
        fft::rfft(&complex(), None, "backward"),
        "only real valued inputs supported for rfft",
    );
}
#[test]
fn invalid_norm() {
    diagnostic(
        fft::fft(&vector(&[1.]), None, "bad"),
        r#"Invalid norm value bad; should be "backward","ortho" or "forward"."#,
    );
}
#[test]
fn irfft_pads_empty_spectrum() {
    let y = fft::irfft(&vector(&[]), Some(5), "backward").unwrap();
    assert_eq!(Array::from_core(y).unwrap().as_f32_vec().unwrap(), vec![0.; 5]);
}
#[test]
fn batched_fft_uses_final_axis() {
    let x = put(&[1.0_f32, 2., 3., 4.], &[2, 2]);
    let y = to_host::<Complex32>(fft::fft(&x, None, "backward").unwrap());
    assert_eq!(y.shape(), &[2, 2]);
    assert_eq!(
        y.iter().copied().collect::<Vec<_>>(),
        vec![3., -1., 7., -1.]
            .into_iter()
            .map(|r| Complex32::new(r, 0.))
            .collect::<Vec<_>>()
    );
}
#[test]
fn shift_all_axes() {
    let x = put(&[1.0_f32, 2., 3., 4., 5., 6.], &[2, 3]);
    let y = fft::fftshift(&x).unwrap();
    assert_eq!(
        Array::from_core(y).unwrap().as_f32_vec().unwrap(),
        vec![6., 4., 5., 3., 1., 2.]
    );
}
#[test]
fn inverse_shift_all_axes() {
    let x = put(&[1.0_f32, 2., 3., 4., 5., 6.], &[2, 3]);
    let y = fft::ifftshift(&x).unwrap();
    assert_eq!(
        Array::from_core(y).unwrap().as_f32_vec().unwrap(),
        vec![5., 6., 4., 2., 3., 1.]
    );
}
#[test]
fn odd_real_transform_recorded_spectra() {
    for (norm, frequency, signal) in [
        (
            "forward",
            [
                Complex32::new(2.2, 0.0),
                Complex32::new(-0.7472136, 1.4490362),
                Complex32::new(0.1472136, 0.63268805),
            ],
            [1.0, -2.0000002, 3.0, 4.0, 5.0],
        ),
        (
            "backward",
            [
                Complex32::new(11.0, 0.0),
                Complex32::new(-3.736068, 7.245181),
                Complex32::new(0.73606795, 3.1634402),
            ],
            [1.0, -2.0, 3.0, 4.0, 5.0],
        ),
        (
            "ortho",
            [
                Complex32::new(4.9193497, 0.0),
                Complex32::new(-1.6708204, 3.2401435),
                Complex32::new(0.32917958, 1.4147334),
            ],
            [1.0000001, -2.0000002, 2.9999998, 4.0000005, 5.0],
        ),
    ] {
        let x = vector(&[1., -2., 3., 4., 5.]);
        let out = to_host::<Complex32>(fft::rfft(&x, None, norm).unwrap());
        assert_eq!(out.shape(), [3]);
        for (got, want) in out.iter().zip(frequency) {
            assert!((*got - want).norm() < 1e-5, "{norm} {got} vs {want}");
        }
        // Feed the same JAX spectrum to both inverses to isolate forward errors.
        let spectrum = put(&frequency, &[frequency.len()]);
        let y = to_host::<f32>(fft::irfft(&spectrum, Some(5), norm).unwrap());
        assert_eq!(y.shape(), [5]);
        for (got, want) in y.iter().zip(signal) {
            assert!((*got - want).abs() < 1e-5, "{norm} {got} vs {want}");
        }
    }
}
#[test]
fn nyquist_sign_and_negative_spacing() {
    // The frequency helpers return f64. These samples used x64.
    assert_eq!(fft::fftfreq(4, -0.5), [-0., -0.5, 1., 0.5]);
    assert_eq!(fft::rfftfreq(4, -0.5), [-0., -0.5, -1.]);
    assert_eq!(fft::fftfreq(5, 0.2), [0., 1., 2., -2., -1.]);
}
