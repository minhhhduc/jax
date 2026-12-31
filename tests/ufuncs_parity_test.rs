//! Recorded from JAX f89b64d60e with jaxlib 0.12.1 on CPU, x64 disabled.
//! Elementwise contracts in JAX numpy.ufuncs and numpy.lax_numpy.
use jax::Array;
use jax::_src::{
    array::PjrtElement,
    core::{CoreIrError, CoreIrValue, SourceErrorClass::*},
    numpy::{lax_numpy as np, ufuncs as u},
};
use ndarray::{ArrayD, IxDyn};
use num_complex::Complex32 as C;
type Output = Result<CoreIrValue, CoreIrError>;
fn put<T: PjrtElement>(v: &[T], shape: &[usize]) -> CoreIrValue {
    let host = ArrayD::from_shape_vec(IxDyn(shape), v.to_vec()).unwrap();
    np::asarray(jax::device_put_default(host.view()).unwrap()).unwrap()
}
fn ints() -> CoreIrValue {
    np::asarray(&[-2_i32, 0, 3][..]).unwrap()
}
fn complex() -> CoreIrValue {
    put(&[C::new(1.5, -2.5)], &[1])
}
fn values<T: PjrtElement>(y: Output) -> Vec<T> {
    Array::from_core(y.unwrap())
        .unwrap()
        .to_host::<T>()
        .unwrap()
        .iter()
        .copied()
        .collect()
}
macro_rules! unary {
    ($($op:ident => $t:ty : $y:expr),+ $(,)?) => {$(
        #[test]
        fn $op() {
            assert_eq!(values::<$t>(u::$op(&ints())), $y);
        }
    )+};
}
unary!(
    positive => i32 : vec![-2, 0, 3],
    negative => i32 : vec![2, 0, -3],
    floor => i32 : vec![-2, 0, 3],
    ceil => i32 : vec![-2, 0, 3],
    abs => i32 : vec![2, 0, 3],
    absolute => i32 : vec![2, 0, 3],
    sign => i32 : vec![-1, 0, 1],
    square => i32 : vec![4, 0, 9],
    fabs => f32 : vec![2.0, 0.0, 3.0],
    rint => f32 : vec![-2.0, 0.0, 3.0],
    real => i32 : vec![-2, 0, 3],
    imag => i32 : vec![0, 0, 0],
    conj => i32 : vec![-2, 0, 3],
    conjugate => i32 : vec![-2, 0, 3],
    bitwise_not => i32 : vec![1, -1, -4],
    invert => i32 : vec![1, -1, -4],
    bitwise_invert => i32 : vec![1, -1, -4],
    logical_not => bool : vec![false, true, false],
    isfinite => bool : vec![true, true, true],
    isnan => bool : vec![false, false, false],
    isinf => bool : vec![false, false, false],
    isposinf => bool : vec![false, false, false],
    isneginf => bool : vec![false, false, false],
);

// Cartesian product of a column [-2,0,3] and row [1,2].
macro_rules! binary {
    ($($op:ident => $t:ty : $y:expr),+ $(,)?) => {$(
        #[test]
        fn $op() {
            let x = put(&[-2_i32, 0, 3], &[3, 1]);
            let y = put(&[1_i32, 2], &[2]);
            let out = Array::from_core(u::$op(&x, &y).unwrap())
                .unwrap()
                .to_host::<$t>()
                .unwrap();
            assert_eq!(out.shape(), &[3, 2]);
            assert_eq!(out.iter().copied().collect::<Vec<$t>>(), $y);
        }
    )+};
}
binary!(
    add => i32 : vec![-1, 0, 1, 2, 4, 5],
    subtract => i32 : vec![-3, -4, -1, -2, 2, 1],
    multiply => i32 : vec![-2, -4, 0, 0, 3, 6],
    power => i32 : vec![-2, 4, 0, 0, 3, 9],
    float_power => f32 : vec![-2.0, 4.0, 0.0, 0.0, 3.0, 9.0],
    divide => f32 : vec![-2.0, -1.0, 0.0, 0.0, 3.0, 1.5],
    true_divide => f32 : vec![-2.0, -1.0, 0.0, 0.0, 3.0, 1.5],
    floor_divide => i32 : vec![-2, -1, 0, 0, 3, 1],
    fmod => i32 : vec![0, 0, 0, 0, 0, 1],
    mod_ => i32 : vec![0, 0, 0, 0, 0, 1],
    remainder => i32 : vec![0, 0, 0, 0, 0, 1],
    maximum => i32 : vec![1, 2, 1, 2, 3, 3],
    minimum => i32 : vec![-2, -2, 0, 0, 1, 2],
    fmax => i32 : vec![1, 2, 1, 2, 3, 3],
    fmin => i32 : vec![-2, -2, 0, 0, 1, 2],
    equal => bool : vec![false, false, false, false, false, false],
    not_equal => bool : vec![true, true, true, true, true, true],
    greater => bool : vec![false, false, false, false, true, true],
    greater_equal => bool : vec![false, false, false, false, true, true],
    less => bool : vec![true, true, true, true, false, false],
    less_equal => bool : vec![true, true, true, true, false, false],
    bitwise_and => i32 : vec![0, 2, 0, 0, 1, 2],
    bitwise_or => i32 : vec![-1, -2, 1, 2, 3, 3],
    bitwise_xor => i32 : vec![-1, -4, 1, 2, 2, 1],
    left_shift => i32 : vec![-4, -8, 0, 0, 6, 12],
    right_shift => i32 : vec![-1, -1, 0, 0, 1, 0],
    logical_and => bool : vec![true, true, false, false, true, true],
    logical_or => bool : vec![true, true, true, true, true, true],
    logical_xor => bool : vec![false, false, true, true, false, false],
    ldexp => f32 : vec![-4.0, -8.0, 0.0, 0.0, 6.0, 12.0],
);

#[track_caller]
fn error(out: Output, class: jax::_src::core::SourceErrorClass, msg: &str) {
    let CoreIrError::Source(e) = out.unwrap_err() else {
        panic!("expected a source error")
    };
    assert_eq!(e.class, class);
    assert_eq!(e.message, msg);
}
#[test]
fn fabs_rejects_complex() {
    error(
        u::fabs(&complex()),
        TypeError,
        "ufunc 'fabs' does not support complex dtypes",
    );
}
#[test]
fn rint_rounds_complex_components_independently() {
    assert_eq!(values::<C>(u::rint(&complex())), vec![C::new(2., -2.)]);
}
#[test]
fn positive_infinity_rejects_complex() {
    error(
        u::isposinf(&complex()),
        ValueError,
        "isposinf/isneginf are not well defined for complex types",
    );
}
#[test]
fn negative_infinity_rejects_complex() {
    error(
        u::isneginf(&complex()),
        ValueError,
        "isposinf/isneginf are not well defined for complex types",
    );
}
#[test]
fn floor_divide_rejects_complex() {
    error(
        u::floor_divide(&complex(), &complex()),
        TypeError,
        "floor_divide does not support complex-valued inputs",
    );
}
#[test]
fn floor_divide_unsigned_preserves_precision() {
    let x = put(&[u32::MAX], &[1]);
    let y = put(&[2_u32], &[1]);
    assert_eq!(values::<u32>(u::floor_divide(&x, &y)), vec![2147483647]);
}
#[test]
fn hypot_complex_error() {
    error(
        u::hypot(&complex(), &ints()),
        ValueError,
        "jnp.hypot is not well defined for complex-valued inputs. Please convert to real values first, such as by using abs(x)",
    );
}
#[test]
fn ldexp_rejects_floating_exponent() {
    error(
        u::ldexp(&ints(), &np::scalar_f32(1.).unwrap()),
        ValueError,
        "ldexp not supported for input types (dtype('int32'), dtype('float32'))",
    );
}
#[test]
fn ldexp_rejects_complex_mantissa() {
    error(
        u::ldexp(&complex(), &ints()),
        ValueError,
        "ldexp not supported for input types (dtype('complex64'), dtype('int32'))",
    );
}
#[test]
fn logaddexp2_equal_infinities() {
    for v in [f32::NEG_INFINITY, f32::INFINITY] {
        let x = np::scalar_f32(v).unwrap();
        assert_eq!(values::<f32>(u::logaddexp2(&x, &x)), vec![v]);
    }
}
#[test]
fn logaddexp2_small_correction() {
    let v = values::<f32>(u::logaddexp2(
        &np::scalar_f32(0.).unwrap(),
        &np::scalar_f32(-30.).unwrap(),
    ));
    assert!((v[0] - 1.3436144e-9).abs() < 1e-15);
}
#[test]
fn fmin_and_fmax_choose_second_when_zeros_equal() {
    for f in [u::fmin, u::fmax] {
        for z in [-0.0f32, 0.] {
            let v = values::<f32>(f(
                &np::scalar_f32(-z).unwrap(),
                &np::scalar_f32(z).unwrap(),
            ));
            assert_eq!(v[0].to_bits(), z.to_bits());
        }
    }
}
#[test]
fn isfinite_complex_requires_both_parts_finite() {
    // ufuncs.py:3735-3736: is_finite(real(x)) & is_finite(imag(x)).
    let re = put(&[1.5_f32, f32::INFINITY, 0.0, f32::NEG_INFINITY], &[4]);
    let im = put(&[-2.5_f32, 0.0, f32::NAN, 2.0], &[4]);
    let x = jax::_src::lax::complex(&re, &im).unwrap();
    assert_eq!(
        values::<bool>(u::isfinite(&x)),
        [true, false, false, false]
    );
}
#[test]
fn isfinite_bool_input_is_true() {
    // ufuncs.py:3738: lax.full_like(x, True, dtype=bool).
    let x = np::asarray(vec![false, true]).unwrap();
    assert_eq!(
        values::<bool>(u::isfinite(&x)),
        [true, true]
    );
}
