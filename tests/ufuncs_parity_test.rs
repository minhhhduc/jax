//! Recorded from JAX f89b64d60e with jaxlib 0.12.1 on CPU, x64 disabled.
//! Elementwise contracts in JAX numpy.ufuncs and numpy.lax_numpy.
use jax::_src::{
    core::{CoreIrError, CoreIrValue, SourceErrorClass::*},
    ndarray_host::{NdArrayValue, NdArrayStorage as S},
    lax::eval::value_as_ndarray_host,
    numpy::{lax_numpy as np, ufuncs as u},
};
use num_complex::Complex32 as C;
use std::sync::Arc;
type Output = Result<CoreIrValue, CoreIrError>;
fn ints() -> CoreIrValue {
    np::array_from_i32(&[-2, 0, 3], &[3]).unwrap()
}
fn complex() -> CoreIrValue {
    Arc::new(NdArrayValue::from_vec_c64(vec![C::new(1.5, -2.5)]))
}
fn values(y: Output) -> S {
    value_as_ndarray_host(&y.unwrap()).unwrap().storage().clone()
}
macro_rules! unary{
 ($($op:ident => $y:expr),+ $(,)?)=>{$(
 #[test]fn $op(){assert_eq!(values(u::$op(&ints())),$y);}
 )+};
}
unary!(
 positive=>S::I32(vec![-2,0,3]),
 negative=>S::I32(vec![2,0,-3]),
 floor=>S::I32(vec![-2,0,3]),
 ceil=>S::I32(vec![-2,0,3]),
 abs=>S::I32(vec![2,0,3]),
 absolute=>S::I32(vec![2,0,3]),
 sign=>S::I32(vec![-1,0,1]),
 square=>S::I32(vec![4,0,9]),
 fabs=>S::F32(vec![2.0,0.0,3.0]),
 rint=>S::F32(vec![-2.0,0.0,3.0]),
 real=>S::I32(vec![-2,0,3]),
 imag=>S::I32(vec![0,0,0]),
 conj=>S::I32(vec![-2,0,3]),
 conjugate=>S::I32(vec![-2,0,3]),
 bitwise_not=>S::I32(vec![1,-1,-4]),
 invert=>S::I32(vec![1,-1,-4]),
 bitwise_invert=>S::I32(vec![1,-1,-4]),
 logical_not=>S::Bool(vec![false,true,false]),
 isfinite=>S::Bool(vec![true,true,true]),
 isnan=>S::Bool(vec![false,false,false]),
 isinf=>S::Bool(vec![false,false,false]),
 isposinf=>S::Bool(vec![false,false,false]),
 isneginf=>S::Bool(vec![false,false,false]),
);

// Cartesian product of a column [-2,0,3] and row [1,2].
macro_rules! binary{
 ($($op:ident=>$y:expr),+ $(,)?)=>{$(
 #[test]fn $op(){
 let x=np::array_from_i32(&[-2,0,3],&[3,1]).unwrap();
 let y=np::array_from_i32(&[1,2],&[2]).unwrap();
 let out=value_as_ndarray_host(&u::$op(&x,&y).unwrap()).unwrap();
 assert_eq!(out.shape(),&[3,2]);
 assert_eq!(out.storage(),&$y);
 }
 )+};
}
binary!(
 add=>S::I32(vec![-1,0,1,2,4,5]),
 subtract=>S::I32(vec![-3,-4,-1,-2,2,1]),
 multiply=>S::I32(vec![-2,-4,0,0,3,6]),
 power=>S::I32(vec![-2,4,0,0,3,9]),
 float_power=>S::F32(vec![-2.0,4.0,0.0,0.0,3.0,9.0]),
 divide=>S::F32(vec![-2.0,-1.0,0.0,0.0,3.0,1.5]),
 true_divide=>S::F32(vec![-2.0,-1.0,0.0,0.0,3.0,1.5]),
 floor_divide=>S::I32(vec![-2,-1,0,0,3,1]),
 fmod=>S::I32(vec![0,0,0,0,0,1]),
 mod_=>S::I32(vec![0,0,0,0,0,1]),
 remainder=>S::I32(vec![0,0,0,0,0,1]),
 maximum=>S::I32(vec![1,2,1,2,3,3]),
 minimum=>S::I32(vec![-2,-2,0,0,1,2]),
 fmax=>S::I32(vec![1,2,1,2,3,3]),
 fmin=>S::I32(vec![-2,-2,0,0,1,2]),
 equal=>S::Bool(vec![false,false,false,false,false,false]),
 not_equal=>S::Bool(vec![true,true,true,true,true,true]),
 greater=>S::Bool(vec![false,false,false,false,true,true]),
 greater_equal=>S::Bool(vec![false,false,false,false,true,true]),
 less=>S::Bool(vec![true,true,true,true,false,false]),
 less_equal=>S::Bool(vec![true,true,true,true,false,false]),
 bitwise_and=>S::I32(vec![0,2,0,0,1,2]),
 bitwise_or=>S::I32(vec![-1,-2,1,2,3,3]),
 bitwise_xor=>S::I32(vec![-1,-4,1,2,2,1]),
 left_shift=>S::I32(vec![-4,-8,0,0,6,12]),
 right_shift=>S::I32(vec![-1,-1,0,0,1,0]),
 logical_and=>S::Bool(vec![true,true,false,false,true,true]),
 logical_or=>S::Bool(vec![true,true,true,true,true,true]),
 logical_xor=>S::Bool(vec![false,false,true,true,false,false]),
 ldexp=>S::F32(vec![-4.0,-8.0,0.0,0.0,6.0,12.0]),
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
    assert_eq!(values(u::rint(&complex())), S::C64(vec![C::new(2., -2.)]));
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
    let x: CoreIrValue = Arc::new(NdArrayValue::from_vec_u32(vec![u32::MAX]));
    let y: CoreIrValue = Arc::new(NdArrayValue::from_vec_u32(vec![2]));
    assert_eq!(values(u::floor_divide(&x, &y)), S::U32(vec![2147483647]));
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
        u::ldexp(&ints(), &np::scalar_f32(1.)),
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
        let x = np::scalar_f32(v);
        assert_eq!(values(u::logaddexp2(&x, &x)), S::F32(vec![v]));
    }
}
#[test]
fn logaddexp2_small_correction() {
    let S::F32(v) = values(u::logaddexp2(&np::scalar_f32(0.), &np::scalar_f32(-30.))) else {
        panic!("expected float32")
    };
    assert!((v[0] - 1.3436144e-9).abs() < 1e-15);
}
#[test]
fn fmin_and_fmax_choose_second_when_zeros_equal() {
    for f in [u::fmin, u::fmax] {
        for z in [-0.0f32, 0.] {
            let S::F32(v) = values(f(&np::scalar_f32(-z), &np::scalar_f32(z))) else {
                panic!("expected float32")
            };
            assert_eq!(v[0].to_bits(), z.to_bits());
        }
    }
}
#[test]
fn isfinite_complex_requires_both_parts_finite() {
    // ufuncs.py:3735-3736: is_finite(real(x)) & is_finite(imag(x)).
    let re = np::array_from_f32(&[1.5, f32::INFINITY, 0.0, f32::NEG_INFINITY], &[4]).unwrap();
    let im = np::array_from_f32(&[-2.5, 0.0, f32::NAN, 2.0], &[4]).unwrap();
    let x = jax::_src::lax::complex(&re, &im).unwrap();
    assert_eq!(
        jax::numpy::try_array(u::isfinite(&x).unwrap())
            .unwrap()
            .as_bool_vec()
            .unwrap(),
        [true, false, false, false]
    );
}
#[test]
fn isfinite_bool_input_is_true() {
    // ufuncs.py:3738: lax.full_like(x, True, dtype=bool).
    let x = np::asarray(vec![false, true]).unwrap();
    assert_eq!(
        jax::numpy::try_array(u::isfinite(&x).unwrap())
            .unwrap()
            .as_bool_vec()
            .unwrap(),
        [true, true]
    );
}
