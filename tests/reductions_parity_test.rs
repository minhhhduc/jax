//! Recorded from JAX f89b64d60e with jaxlib 0.12.1 on CPU, x64 disabled.
//! JAX 0.12.1 numpy.reductions, default dtypes with x64 disabled.
use jax::_src::dtypes::DType;
use jax::_src::{
    core::{CoreIrError, CoreIrValue, SourceErrorClass},
    ndarray_host::{NdArrayValue, NdArrayStorage as S},
    numpy::{lax_numpy as np, reductions as r},
};
use jax::Array;
use num_complex::Complex32;
use std::sync::Arc;
type Output = Result<CoreIrValue, CoreIrError>;
fn floats(xs: &[f32]) -> CoreIrValue {
    np::array_from_f32(xs, &[xs.len()]).unwrap()
}
fn ints(xs: &[i32]) -> CoreIrValue {
    np::array_from_i32(xs, &[xs.len()]).unwrap()
}
#[track_caller]
fn check(y: Output, shape: &[usize], expected: S) {
    let a = Array::from_core(y.unwrap()).unwrap().to_host().unwrap();
    assert_eq!(a.shape(), shape);
    assert_eq!(a.storage(), &expected);
}
#[track_caller]
fn nan(y: Output) {
    let a = Array::from_core(y.unwrap()).unwrap().to_host().unwrap();
    assert!(a.shape().is_empty());
    let S::F32(v) = a.storage() else {
        panic!("expected float32, got {:?}", a.dtype())
    };
    assert!(v[0].is_nan(), "{v:?}");
}
macro_rules! rows {
    ($op:ident,$out:expr) => {
        #[test]
        fn $op() {
            let input = np::array_from_i32(&[0, 2, 4, -1, 1, 3], &[2, 3]).unwrap();
            for (axis, keep, shape) in [(1, true, &[2, 1][..]), (-1, false, &[2][..])] {
                check(r::$op(&input, Some(&[axis]), keep), shape, $out);
            }
        }
    };
}
rows!(sum, S::I32(vec![6, 3]));
rows!(prod, S::I32(vec![0, -3]));
rows!(mean, S::F32(vec![2.0, 1.0]));
rows!(min, S::I32(vec![0, -1]));
rows!(max, S::I32(vec![4, 3]));
rows!(ptp, S::I32(vec![4, 4]));
rows!(any, S::Bool(vec![true, true]));
rows!(all, S::Bool(vec![false, true]));
rows!(count_nonzero, S::I32(vec![2, 3]));
rows!(nansum, S::I32(vec![6, 3]));
rows!(nanprod, S::I32(vec![0, -3]));
rows!(nanmax, S::I32(vec![4, 3]));
rows!(nanmin, S::I32(vec![0, -1]));
rows!(nanmean, S::F32(vec![2.0, 1.0]));

macro_rules! moments {
    ($op:ident,$expected:expr) => {
        #[test]
        fn $op() {
            let a = np::array_from_i32(&[0, 2, 4, -1, 1, 3], &[2, 3]).unwrap();
            check(
                r::$op(&a, Some(&[-1]), 1., true),
                &[2, 1],
                S::F32(vec![$expected; 2]),
            );
        }
    };
}
moments!(var, 4.0);
moments!(std, 2.0);
moments!(nanvar, 4.0);
moments!(nanstd, 2.0);

#[test]
fn duplicate_after_canonicalization() {
    let CoreIrError::Source(e) = r::sum(&ints(&[1]), Some(&[0, -1]), false).unwrap_err() else {
        panic!("expected a source error")
    };
    assert_eq!(e.class, SourceErrorClass::ValueError);
    assert_eq!(e.message, "duplicate value in 'axis': (0, -1)");
}
#[test]
fn zero_width_reduction_identities() {
    let x = np::array_from_i32(&[], &[2, 0]).unwrap();
    check(r::sum(&x, Some(&[1]), false), &[2], S::I32(vec![0, 0]));
    check(r::prod(&x, Some(&[1]), false), &[2], S::I32(vec![1, 1]));
    check(
        r::any(&x, Some(&[1]), false),
        &[2],
        S::Bool(vec![false, false]),
    );
    check(
        r::all(&x, Some(&[1]), false),
        &[2],
        S::Bool(vec![true, true]),
    );
}
#[test]
fn all_nan_identities() {
    let x = floats(&[f32::NAN; 2]);
    check(r::nansum(&x, None, false), &[], S::F32(vec![0.]));
    check(r::nanprod(&x, None, false), &[], S::F32(vec![1.]));
    for f in [r::nanmean, r::nanmin, r::nanmax] {
        nan(f(&x, None, false));
    }
}
#[test]
fn complex_nanvar_uses_magnitude_squared() {
    let x: CoreIrValue = Arc::new(NdArrayValue::from_vec_c64(vec![
        Complex32::new(1., 1.),
        Complex32::new(-1., -1.),
        Complex32::new(f32::NAN, 1.),
    ]));
    check(r::nanvar(&x, None, 0., false), &[], S::F32(vec![2.]));
}
#[test]
fn nanvar_zero_degrees_of_freedom() {
    nan(r::nanvar(&floats(&[1., 3., f32::NAN]), None, 2., false));
}
#[test]
fn nanvar_negative_degrees_of_freedom() {
    nan(r::nanvar(&floats(&[1., 3., f32::NAN]), None, 3., false));
}
#[test]
fn nanstd_zero_degrees_of_freedom() {
    nan(r::nanstd(&floats(&[1., 3., f32::NAN]), None, 2., false));
}
#[test]
fn cumsum_default_keeps_int8() {
    let x: CoreIrValue = Arc::new(NdArrayValue::from_vec_i8(vec![127, 1]));
    check(r::cumsum(&x, None, None), &[2], S::I8(vec![127, -128]));
}
#[test]
fn cumprod_default_keeps_uint8() {
    let x: CoreIrValue = Arc::new(NdArrayValue::from_vec_u8(vec![128, 2]));
    check(r::cumprod(&x, None, None), &[2], S::U8(vec![128, 0]));
}
#[test]
fn cumsum_explicit_dtype_casts_before_accumulation() {
    let x: CoreIrValue = Arc::new(NdArrayValue::from_vec_i8(vec![127, 1]));
    check(
        r::cumsum(&x, None, Some(DType::Int32)),
        &[2],
        S::I32(vec![127, 128]),
    );
}
#[test]
fn cumprod_explicit_dtype_casts_before_accumulation() {
    let x: CoreIrValue = Arc::new(NdArrayValue::from_vec_u8(vec![128, 2]));
    check(
        r::cumprod(&x, None, Some(DType::Uint32)),
        &[2],
        S::U32(vec![128, 256]),
    );
}
#[test]
fn cumsum_boolean_output_tests_nonzero_before_summing() {
    check(
        r::cumsum(&ints(&[-1, 1]), None, Some(DType::Bool)),
        &[2],
        S::Bool(vec![true, true]),
    );
}
#[test]
fn nancumsum_preserves_integer_dtype() {
    check(
        r::nancumsum(&ints(&[1, 2, 3]), None),
        &[3],
        S::I32(vec![1, 3, 6]),
    );
}
#[test]
fn nancumprod_preserves_integer_dtype() {
    check(
        r::nancumprod(&ints(&[1, 2, 3]), None),
        &[3],
        S::I32(vec![1, 2, 6]),
    );
}
#[test]
fn nan_cumulative_identities() {
    let x = floats(&[f32::NAN, 2., f32::NAN, 3.]);
    check(r::nancumsum(&x, None), &[4], S::F32(vec![0., 2., 2., 5.]));
    check(r::nancumprod(&x, None), &[4], S::F32(vec![1., 2., 2., 6.]));
}
#[test]
fn quantile_clamps_gather_indices() {
    for (q, v) in [(-0.5, 1.), (1.5, 3.)] {
        check(r::quantile(&ints(&[1, 3]), q, false), &[], S::F32(vec![v]));
    }
}
#[test]
fn nanpercentile_clamps_after_excluding_nan() {
    let x = floats(&[f32::NAN, 2., 4.]);
    for (q, v) in [(-50., 2.), (150., 4.)] {
        check(r::percentile(&x, q, true), &[], S::F32(vec![v]));
    }
}
#[test]
fn quantile_nan_probability() {
    nan(r::quantile(&floats(&[1., 2.]), f64::NAN, false));
}
#[test]
fn median_nan_and_nanmedian() {
    let x = floats(&[f32::NAN, 1., 4., 3., 5.]);
    nan(r::median(&x));
    check(r::nanmedian(&x), &[], S::F32(vec![3.5]));
    nan(r::nanmedian(&floats(&[])));
}
#[test]
fn median_with_negative_infinity_uses_weighted_sum() {
    check(
        r::median(&floats(&[f32::NEG_INFINITY, 2.])),
        &[],
        S::F32(vec![f32::NEG_INFINITY]),
    );
}
