//! Special functions from `jax/_src/scipy/special.py`, composed over `lax` primitives.

use std::sync::Arc;

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::ndarray_host::{host_error, NdArrayValue};

fn wrap(array: NdArrayValue) -> CoreIrValue {
    Arc::new(array) as CoreIrValue
}

use crate::numpy::NumpyOperand;

/// `jax.scipy.special.gammaln` (`chlo.lgamma`, `jax/_src/scipy/special.py:61`).
fn gammaln_core(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    unary_prim(x, crate::_src::lax::lax::lgamma_p())
}
pub fn gammaln<X: NumpyOperand + ?Sized>(x: &X) -> X::Output {
    X::finish(x.core_value().and_then(|v| gammaln_core(&v)))
}

/// `jax.scipy.special.digamma` (`chlo.digamma`, `jax/_src/scipy/special.py:487`).
pub fn digamma<X: NumpyOperand + ?Sized>(x: &X) -> X::Output {
    X::finish(
        x.core_value()
            .and_then(|v| unary_prim(&v, crate::_src::lax::lax::digamma_p())),
    )
}

fn promote_inexact_core(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::dtypes::DType;
    let dt = crate::_src::numpy::lax_numpy::value_dtype(x)?;
    let target = match dt {
        DType::Float32 | DType::Float64 | DType::Complex64 | DType::Complex128 => dt,
        DType::Int64 | DType::Uint64 => DType::Float64,
        _ => DType::Float32,
    };
    if dt == target {
        Ok(Arc::clone(x))
    } else {
        crate::_src::numpy::lax_numpy::astype(x, target)
    }
}

fn scalar_like_dtype(dtype: crate::_src::dtypes::DType, value: f64) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::dtypes::DType;
    use crate::_src::ndarray_host::NdArrayStorage;
    let storage = match dtype {
        DType::Float64 => NdArrayStorage::F64(vec![value]),
        _ => NdArrayStorage::F32(vec![value as f32]),
    };
    let arr = NdArrayValue::from_storage(vec![], storage).map_err(host_error)?;
    Ok(wrap(arr))
}

fn unary_prim(
    x: &CoreIrValue,
    prim: &crate::_src::core::PrimitiveRef,
) -> Result<CoreIrValue, CoreIrError> {
    let x = promote_inexact_core(x)?;
    crate::_src::numpy::lax_numpy::unary(prim, &x)
}

/// `jax.scipy.special.expit` (matching `jax/_src/scipy/special.py:1589-1604`).
pub fn expit<X: NumpyOperand + ?Sized>(x: &X) -> X::Output {
    X::finish(
        x.core_value()
            .and_then(|v| unary_prim(&v, crate::_src::lax::lax::logistic_p())),
    )
}

/// `jax.scipy.special.logit` (matching `jax/_src/scipy/special.py:1539-1586`).
fn logit_core(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::lax::{eval::host_shape, lax};
    use crate::_src::numpy::lax_numpy as jnp;
    let x = promote_inexact_core(x)?;
    let dt = jnp::value_dtype(&x)?;
    let shape = host_shape(&x)?;
    let scalar_bcast = |v: f64| -> Result<CoreIrValue, CoreIrError> {
        let s = scalar_like_dtype(dt, v)?;
        if shape.is_empty() {
            Ok(s)
        } else {
            lax::broadcast_in_dim(&s, &shape, &[])
        }
    };
    let half = scalar_bcast(0.5)?;
    let one = scalar_bcast(1.0)?;
    let two = scalar_bcast(2.0)?;
    let quarter = scalar_bcast(0.25)?;
    let lt_half = lax::lt(&x, &half)?;
    let one_minus_x = lax::sub(&one, &x)?;
    let p = lax::select(&lt_half, &x, &one_minus_x)?;
    let half_minus_x = lax::sub(&half, &x)?;
    let x_minus_half = lax::sub(&x, &half)?;
    let d = lax::select(&lt_half, &half_minus_x, &x_minus_half)?;
    let near_half = lax::le(&d, &quarter)?;
    let two_d_over_p = lax::div(&lax::mul(&two, &d)?, &p)?;
    let neg_p = lax::neg(&p)?;
    let l1p = lax::log1p(&lax::select(&near_half, &two_d_over_p, &neg_p)?)?;
    let neg_l1p = lax::neg(&l1p)?;
    let far_branch = lax::sub(&lax::log(&p)?, &l1p)?;
    let res = lax::select(&near_half, &neg_l1p, &far_branch)?;
    let neg_res = lax::neg(&res)?;
    lax::select(&lt_half, &res, &neg_res)
}
pub fn logit<X: NumpyOperand + ?Sized>(x: &X) -> X::Output {
    X::finish(x.core_value().and_then(|v| logit_core(&v)))
}

/// `jax.scipy.special.ndtr` (`0.5 * erfc(-x / sqrt(2))`, `jax/_src/scipy/special.py:2216`).
fn ndtr_core(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::lax::{eval::host_shape, lax};
    use crate::_src::numpy::lax_numpy as jnp;
    let x = promote_inexact_core(x)?;
    let dt = jnp::value_dtype(&x)?;
    let shape = host_shape(&x)?;
    let bcast = |v: f64| -> Result<CoreIrValue, CoreIrError> {
        let s = scalar_like_dtype(dt, v)?;
        if shape.is_empty() {
            Ok(s)
        } else {
            lax::broadcast_in_dim(&s, &shape, &[])
        }
    };
    let half = bcast(0.5)?;
    let neg_inv_sqrt2 = bcast(-std::f64::consts::FRAC_1_SQRT_2)?;
    let scaled = lax::mul(&x, &neg_inv_sqrt2)?;
    let erfc_val = jnp::unary(lax::erfc_p(), &scaled)?;
    lax::mul(&half, &erfc_val)
}
pub fn ndtr<X: NumpyOperand + ?Sized>(x: &X) -> X::Output {
    X::finish(x.core_value().and_then(|v| ndtr_core(&v)))
}

fn erfcx_large_core(ax_in: &CoreIrValue, dt: crate::_src::dtypes::DType, shape: &[usize]) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::dtypes::DType;
    use crate::_src::lax::lax;
    const ERFC32_G_1_2: [f32; 8] = [
        f32::from_bits(0x3eaec7e6), f32::from_bits(0xbe9e479d), f32::from_bits(0x3e1845e3), f32::from_bits(0x3c2011a7),
        f32::from_bits(0xbde36064), f32::from_bits(0x3e146855), f32::from_bits(0xbdfdab82), f32::from_bits(0x3d83e3ca),
    ];
    const ERFC32_G_2_8: [f32; 8] = [
        f32::from_bits(0x3efe6191), f32::from_bits(0xbeb61e65), f32::from_bits(0xbe452cfa), f32::from_bits(0x3f33aab7),
        f32::from_bits(0xbf29b19c), f32::from_bits(0xbe5f495e), f32::from_bits(0x3fd38637), f32::from_bits(0xc0071420),
    ];
    const ERFC32_G_8_INF: [f32; 4] = [
        f32::from_bits(0x3f106eba), f32::from_bits(0xbf58a3c3), f32::from_bits(0x4006c668), f32::from_bits(0xc0cdeacb),
    ];
    const ERFC64_G_1_2: [f64; 18] = [
        f64::from_bits(0x3fd5d8fcc4ff299f), f64::from_bits(0xbfd3c8f3c0e9713f), f64::from_bits(0x3fc308b5d651d692),
        f64::from_bits(0x3f840539e936fdf9), f64::from_bits(0xbfbc6a3b77e2cbdc), f64::from_bits(0x3fc28273e28c6857),
        f64::from_bits(0xbfbfb639fa6102fa), f64::from_bits(0x3fb23e180fbac86e), f64::from_bits(0xbf8333520f71b863),
        f64::from_bits(0xbfa68564659148d6), f64::from_bits(0x3fb3f0ccd3895528), f64::from_bits(0xbfb69af0c554c522),
        f64::from_bits(0x3fb3a785279c5119), f64::from_bits(0xbfa94c906e0eee1b), f64::from_bits(0x3f90d917547d50b9),
        f64::from_bits(0x3f94af285199dcf0), f64::from_bits(0xbfb2cdbbf2120b51), f64::from_bits(0x3fb61423e2bd69ed),
    ];
    const ERFC64_G_2_4: [f64; 16] = [
        f64::from_bits(0x3fde564643a22ec1), f64::from_bits(0xbfd7d2245a3fab2d), f64::from_bits(0xbfb3a22e2716d9b4),
        f64::from_bits(0x3fe11bd8bc5ed735), f64::from_bits(0xbfe4dfa3c7c26ea4), f64::from_bits(0x3fcb7b2f445357ee),
        f64::from_bits(0x3fe67b14c9ce96fa), f64::from_bits(0xbffa31adbd26f844), f64::from_bits(0x3ffccbc138251430),
        f64::from_bits(0xbfd83c9b3a976bcb), f64::from_bits(0xc0071000220096a0), f64::from_bits(0x401bdbeaa0846d38),
        f64::from_bits(0xc0224148b88fc5a6), f64::from_bits(0x40133e7aee6b38db), f64::from_bits(0x402b80e9a3646cb3),
        f64::from_bits(0xc0434f75fb625e77),
    ];
    const ERFC64_G_4_12: [f64; 15] = [
        f64::from_bits(0x3fe20dd7504362c6), f64::from_bits(0x3e3c76beba6f246c), f64::from_bits(0xbfeb14c47c4fdd1f),
        f64::from_bits(0x3f02769f70118d67), f64::from_bits(0x4000ead78b59c354), f64::from_bits(0x3f95842cd55f8dc8),
        f64::from_bits(0xc01ed7ea8a970b71), f64::from_bits(0x400a8269ce322d02), f64::from_bits(0x4018f40d19cd55a0),
        f64::from_bits(0x4064dcb55c4285fb), f64::from_bits(0xc08d85fd73493477), f64::from_bits(0x40a3224fc40f7246),
        f64::from_bits(0xc0acabf0ba59224f), f64::from_bits(0x40a85ccc633f9b37), f64::from_bits(0xc0926fdae0850b99),
    ];
    const ERFC64_G_12_INF: [f64; 9] = [
        f64::from_bits(0x3fe20dd750429b6d), f64::from_bits(0xbfeb14c2f863e731), f64::from_bits(0x4000ecf9db3a64c3),
        f64::from_bits(0xc01d9eb537ff0ebf), f64::from_bits(0x4040a943fa7b85f5), f64::from_bits(0xc066e827a9457943),
        f64::from_bits(0x40928f33e00c3a43), f64::from_bits(0xc0c0b1a528ddb599), f64::from_bits(0x40e94b1159b4e5f9),
    ];
    const INV_SQRT_PI_F32_HI: f32 = f32::from_bits(0x3f106ebb);
    const INV_SQRT_PI_F32_LO: f32 = f32::from_bits(0xb2fbd649);
    const INV_SQRT_PI_F64_HI: f64 = f64::from_bits(0x3fe20dd750429b6d);

    let bcast = |v: f64| -> Result<CoreIrValue, CoreIrError> {
        let s = scalar_like_dtype(dt, v)?;
        if shape.is_empty() { Ok(s) } else { lax::broadcast_in_dim(&s, shape, &[]) }
    };
    let horner_f64 = |x: &CoreIrValue, cs: &[f64]| -> Result<CoreIrValue, CoreIrError> {
        let mut acc = bcast(*cs.last().expect("non-empty coeffs"))?;
        for &c in cs.iter().rev().skip(1) {
            acc = lax::add(&lax::mul(&acc, x)?, &bcast(c)?)?;
        }
        Ok(acc)
    };
    let horner_f32 = |x: &CoreIrValue, cs: &[f32]| -> Result<CoreIrValue, CoreIrError> {
        let mut acc = bcast(*cs.last().expect("non-empty coeffs") as f64)?;
        for &c in cs.iter().rev().skip(1) {
            acc = lax::add(&lax::mul(&acc, x)?, &bcast(c as f64)?)?;
        }
        Ok(acc)
    };

    let ax = lax::max(ax_in, &bcast(1.0)?)?;
    let u = lax::reciprocal(&ax)?;
    let t = lax::square(&u)?;
    let g = if dt == DType::Float32 {
        let g12 = horner_f32(&lax::sub(&u, &bcast(0.75)?)?, &ERFC32_G_1_2)?;
        let g28 = horner_f32(&lax::sub(&u, &bcast(0.3125)?)?, &ERFC32_G_2_8)?;
        let g8i = horner_f32(&t, &ERFC32_G_8_INF)?;
        lax::select(&lax::lt(&ax, &bcast(2.0)?)?, &g12, &lax::select(&lax::lt(&ax, &bcast(8.0)?)?, &g28, &g8i)?)?
    } else {
        let g12 = horner_f64(&lax::sub(&u, &bcast(0.75)?)?, &ERFC64_G_1_2)?;
        let g24 = horner_f64(&lax::sub(&u, &bcast(0.375)?)?, &ERFC64_G_2_4)?;
        let g412 = horner_f64(&u, &ERFC64_G_4_12)?;
        let g12i = horner_f64(&t, &ERFC64_G_12_INF)?;
        lax::select(
            &lax::lt(&ax, &bcast(2.0)?)?,
            &g12,
            &lax::select(
                &lax::lt(&ax, &bcast(4.0)?)?,
                &g24,
                &lax::select(&lax::lt(&ax, &bcast(12.0)?)?, &g412, &g12i)?,
            )?,
        )?
    };
    let grad_large = lax::mul(&lax::neg(&t)?, &g)?;
    let half_grad = lax::mul(&bcast(0.5)?, &grad_large)?;
    if dt == DType::Float32 {
        let rem = lax::add(&bcast(INV_SQRT_PI_F32_LO as f64)?, &half_grad)?;
        let num = lax::add(&bcast(INV_SQRT_PI_F32_HI as f64)?, &rem)?;
        let scale = lax::select(&lax::gt(&ax, &bcast(18446744073709551616.0)?)?, &bcast(5.421010862427522e-20)?, &bcast(1.0)?)?;
        lax::div(&lax::mul(&num, &scale)?, &lax::mul(&ax, &scale)?)
    } else {
        let num = lax::add(&bcast(INV_SQRT_PI_F64_HI)?, &half_grad)?;
        lax::div(&num, &ax)
    }
}

/// `jax.scipy.special.log_ndtr` (`jax/_src/lax/erf.py:1055`).
fn log_ndtr_core(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::lax::{eval::host_shape, lax};
    use crate::_src::numpy::lax_numpy as jnp;
    let x = promote_inexact_core(x)?;
    let dt = jnp::value_dtype(&x)?;
    let shape = host_shape(&x)?;
    let bcast = |v: f64| -> Result<CoreIrValue, CoreIrError> {
        let s = scalar_like_dtype(dt, v)?;
        if shape.is_empty() { Ok(s) } else { lax::broadcast_in_dim(&s, &shape, &[]) }
    };
    let ax = lax::abs(&x)?;
    let ndtr_neg_ax = ndtr_core(&lax::neg(&ax)?)?;
    let erfcx = erfcx_large_core(&lax::mul(&ax, &bcast(std::f64::consts::FRAC_1_SQRT_2)?)?, dt, &shape)?;
    let tail = lax::add(
        &lax::mul(&bcast(-2.0)?, &lax::square(&lax::mul(&bcast(0.5)?, &ax)?)?)?,
        &lax::log(&lax::mul(&bcast(0.5)?, &erfcx)?)?,
    )?;
    lax::select(
        &lax::gt(&x, &bcast(0.0)?)?,
        &lax::log1p(&lax::neg(&ndtr_neg_ax)?)?,
        &lax::select(
            &lax::ge(&x, &bcast(-std::f64::consts::SQRT_2)?)?,
            &lax::log(&ndtr_neg_ax)?,
            &tail,
        )?,
    )
}
pub fn log_ndtr<X: NumpyOperand + ?Sized>(x: &X) -> X::Output {
    X::finish(x.core_value().and_then(|v| log_ndtr_core(&v)))
}

/// `jax.scipy.special.ndtri` via `erf_inv_core` from `jax/_src/lax/erf.py:1693`.
fn ndtri_core(p: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::dtypes::DType;
    use crate::_src::lax::{eval::host_shape, lax};
    use crate::_src::ndarray_host::NdArrayStorage;
    use crate::_src::numpy::lax_numpy as jnp;

    const ERFINV32_W_CUTS: [f32; 2] = [f32::from_bits(0x40600000), f32::from_bits(0x41908000)];
    const ERFINV32_SHIFTS: [f32; 2] = [f32::from_bits(0x40400000), f32::from_bits(0x40e00000)];
    const NDTRI32_K_H: f32 = f32::from_bits(0x3fb50000);
    const NDTRI32_P: [[f32; 9]; 3] = [
        [f32::from_bits(0x3fedfb67), f32::from_bits(0x3eb55318), f32::from_bits(0xba65ac75), f32::from_bits(0xbb3045a2), f32::from_bits(0x39959087), f32::from_bits(0x37b68b4a), f32::from_bits(0xb6fa3076), f32::from_bits(0x33febbc8), f32::from_bits(0x34069f0a)],
        [f32::from_bits(0xbe71aa19), f32::from_bits(0x3b8055fd), f32::from_bits(0x3c1e8844), f32::from_bits(0xbb9fbcbf), f32::from_bits(0x3ad5565f), f32::from_bits(0xb9a09b12), f32::from_bits(0xb89aa656), f32::from_bits(0x389f8d15), f32::from_bits(0xb78e10a9)],
        [f32::from_bits(0xbe3c98d0), f32::from_bits(0x3c49a5e4), f32::from_bits(0xba3e1ccb), f32::from_bits(0x3707d7df), f32::from_bits(0x37122646), f32::from_bits(0xb603f408), f32::from_bits(0x34d6cdec), f32::from_bits(0xb4047e81), f32::from_bits(0x329e7704)],
    ];
    const ERFINV64_W_CUTS: [f64; 4] = [f64::from_bits(0x4012000000000000), f64::from_bits(0x4030000000000000), f64::from_bits(0x4042800000000000), f64::from_bits(0x4062000000000000)];
    const ERFINV64_SHIFTS: [f64; 4] = [f64::from_bits(0x4008000000000000), f64::from_bits(0x4014000000000000), f64::from_bits(0x4022000000000000), f64::from_bits(0x4033800000000000)];
    const NDTRI64_K_H: f64 = f64::from_bits(0x3ff6a09e68000000);
    const NDTRI64_P: [[f64; 20]; 5] = [
        [f64::from_bits(0x4000494328c11f68), f64::from_bits(0x3fd67d684b8bd0d5), f64::from_bits(0xbf7247225e75ba10), f64::from_bits(0xbf6110805d0604b2), f64::from_bits(0x3f347c6a064c0769), f64::from_bits(0x3eb18e0cb604677e), f64::from_bits(0xbed901f3e49ecb21), f64::from_bits(0x3ea43636db9d70a2), f64::from_bits(0x3e6e65e87a338d15), f64::from_bits(0xbe5325f34412e34e), f64::from_bits(0x3e05c925408877ca), f64::from_bits(0x3df4ca8526267166), f64::from_bits(0xbdc7ba3536bbbec5), f64::from_bits(0xbd81b3d75563af1a), f64::from_bits(0x3d736b513a3c3d5b), f64::from_bits(0xbd325f97285d3bc1), f64::from_bits(0xbd13728996b01934), f64::from_bits(0x3ce92e5e5fa2cb94), f64::from_bits(0x3ca34c83cb67b8a6), f64::from_bits(0xbc8acf9c4a320a36)],
        [f64::from_bits(0xbfce441d8be4c3ad), f64::from_bits(0x3f6ed8234b66041a), f64::from_bits(0x3f83d249de327a56), f64::from_bits(0xbf73f4abbe9c170d), f64::from_bits(0x3f5a7885c3c296ff), f64::from_bits(0xbf3480b7df92653e), f64::from_bits(0xbf0b1e108357f884), f64::from_bits(0x3f14b531a7fc52ff), f64::from_bits(0xbf01dc3003028c2f), f64::from_bits(0x3ece4528e6b26637), f64::from_bits(0x3ed2abf090c0722b), f64::from_bits(0xbec7e2254f12d186), f64::from_bits(0x3ea20dd5ed0a343c), f64::from_bits(0x3e924368bd08457f), f64::from_bits(0xbe8e65a6ebcfc888), f64::from_bits(0x3e6afde942fab73c), f64::from_bits(0x3e569efbb197c7ae), f64::from_bits(0xbe50093c0225e999), f64::from_bits(0x3e0e4a0876288ad6), f64::from_bits(0x3e0f0d47baf6bcb8)],
        [f64::from_bits(0xbfcb2b7b1a2ff71c), f64::from_bits(0x3f8dd5549ebcfec0), f64::from_bits(0xbf29b6bdc0636ce0), f64::from_bits(0xbf33edcf340d0579), f64::from_bits(0x3f1c2b5bdb78bfce), f64::from_bits(0xbefd28159778d37a), f64::from_bits(0x3edaacfa8c92a2f4), f64::from_bits(0xbeb6be03bf46678d), f64::from_bits(0x3e926e8395f1f627), f64::from_bits(0xbe6c7f968bb2147f), f64::from_bits(0x3e448d07eb481d54), f64::from_bits(0xbe18b2187adf74bf), f64::from_bits(0x3dd254242c3809ee), f64::from_bits(0x3dd78b8f4cdb8771), f64::from_bits(0xbdcf20e8edb60dc0), f64::from_bits(0x3dbc421e187080b9), f64::from_bits(0xbda5cf04feb50101), f64::from_bits(0x3d865ad647afa4f8), f64::from_bits(0xbd11e0712564e325), f64::from_bits(0xbd421aaa0ee852d4)],
        [f64::from_bits(0xbfc4f30422c407cf), f64::from_bits(0x3f837c0967c8044f), f64::from_bits(0xbf42f3578ef61b8d), f64::from_bits(0x3efe7b53d46362c8), f64::from_bits(0xbe9678fdeb8075ac), f64::from_bits(0xbe8cd30e1818fe2d), f64::from_bits(0x3e68eeeb8c790b52), f64::from_bits(0xbe3ef8067d440c86), f64::from_bits(0x3e10f7ba63868244), f64::from_bits(0xbde165033b6c620d), f64::from_bits(0x3db119f78d647a46), f64::from_bits(0xbd80534d25c884da), f64::from_bits(0x3d4e6d71c7211099), f64::from_bits(0xbd1be493db6c5e64), f64::from_bits(0x3ce9c43a232d9c07), f64::from_bits(0xbcb70813fb19231a), f64::from_bits(0x3c80c2174a0c8ce1), f64::from_bits(0xbc4ced2868e22e89), f64::from_bits(0x3c28a17cd7e96200), f64::from_bits(0xbbf518570c182bf7)],
        [f64::from_bits(0xbfba7af65743d660), f64::from_bits(0x3f6c45d6cafd81f2), f64::from_bits(0xbf20fd715b65ab27), f64::from_bits(0x3ed51b6a937534b5), f64::from_bits(0xbe8a5167dcb6d500), f64::from_bits(0x3e4024da42857645), f64::from_bits(0xbdf30e0565828cb7), f64::from_bits(0x3da4d5a4d0326a65), f64::from_bits(0xbd53430e913d10b6), f64::from_bits(0x3cf3e08cf0897759), f64::from_bits(0x3caf599e21836bc3), f64::from_bits(0xbc823ec07f0c81c5), f64::from_bits(0x3c46d98804f9ac97), f64::from_bits(0xbc08fcbc70762358), f64::from_bits(0x3bcecf92b25a9dab), f64::from_bits(0xbb8e15c809d29bf6), f64::from_bits(0x3b2d53b0574b4157), f64::from_bits(0xbae6fe0b0aeaa851), f64::from_bits(0x3ad7d21d290ddc3f), f64::from_bits(0xba9553dbd7f1f0af)],
    ];

    let p = promote_inexact_core(p)?;
    let dt = jnp::value_dtype(&p)?;
    let int_dt = if dt == DType::Float64 { DType::Int64 } else { DType::Int32 };
    let shape = host_shape(&p)?;
    let bcast = |v: f64| -> Result<CoreIrValue, CoreIrError> {
        let s = scalar_like_dtype(dt, v)?;
        if shape.is_empty() { Ok(s) } else { lax::broadcast_in_dim(&s, &shape, &[]) }
    };
    let mask_const = |m: i64| -> Result<CoreIrValue, CoreIrError> {
        let storage = if int_dt == DType::Int64 {
            NdArrayStorage::I64(vec![m])
        } else {
            NdArrayStorage::I32(vec![m as i32])
        };
        let s = Arc::new(NdArrayValue::from_storage(vec![], storage).map_err(host_error)?) as CoreIrValue;
        if shape.is_empty() { Ok(s) } else { lax::broadcast_in_dim(&s, &shape, &[]) }
    };
    let zero = bcast(0.0)?;
    let half = bcast(0.5)?;
    let one = bcast(1.0)?;
    let two = bcast(2.0)?;

    let is_nan = lax::not(&lax::eq(&p, &p)?)?;
    let out_of_bounds = lax::bitwise_or(&lax::bitwise_or(&lax::lt(&p, &zero)?, &lax::gt(&p, &one)?)?, &is_nan)?;
    let is_edge = lax::bitwise_or(&lax::eq(&p, &zero)?, &lax::eq(&p, &one)?)?;
    let p_safe = lax::select(&lax::bitwise_or(&out_of_bounds, &is_edge)?, &half, &p)?;
    let a_safe = lax::select(&lax::gt(&p_safe, &half)?, &lax::sub(&one, &p_safe)?, &p_safe)?;
    let x = lax::mul(&two, &lax::sub(&p_safe, &half)?)?;
    let q = lax::mul(&two, &a_safe)?;
    let ax = lax::abs(&x)?;
    let w = lax::neg(&lax::log(&lax::mul(&q, &lax::add(&one, &ax)?)?)?)?;

    let pick_chain = |conds: &[CoreIrValue], vals: &[f64]| -> Result<CoreIrValue, CoreIrError> {
        let mut acc = bcast(*vals.last().expect("non-empty vals"))?;
        for (cond, &v) in conds.iter().zip(vals.iter()).rev() {
            acc = lax::select(cond, &bcast(v)?, &acc)?;
        }
        Ok(acc)
    };

    let (conds, c1, k_h, shift, poly, mask) = if dt == DType::Float32 {
        let c0 = lax::lt(&w, &bcast(ERFINV32_W_CUTS[0] as f64)?)?;
        let c1_cond = lax::lt(&w, &bcast(ERFINV32_W_CUTS[1] as f64)?)?;
        let conds = [c0, c1_cond];
        let sh = pick_chain(&conds, &[0.0, ERFINV32_SHIFTS[0] as f64, ERFINV32_SHIFTS[1] as f64])?;
        let w_safe = lax::select(&conds[0], &one, &w)?;
        let z = lax::sqrt(&w_safe)?;
        let t = lax::select(&conds[0], &lax::sub(&w, &bcast(0.5 * ERFINV32_W_CUTS[0] as f64)?)?, &lax::sub(&z, &sh)?)?;
        let mut acc = pick_chain(&conds, &[NDTRI32_P[0][8] as f64, NDTRI32_P[1][8] as f64, NDTRI32_P[2][8] as f64])?;
        for i in (0..8).rev() {
            let ci = pick_chain(&conds, &[NDTRI32_P[0][i] as f64, NDTRI32_P[1][i] as f64, NDTRI32_P[2][i] as f64])?;
            acc = lax::add(&lax::mul(&acc, &t)?, &ci)?;
        }
        (conds[0].clone(), z, NDTRI32_K_H as f64, w_safe, acc, -(1_i64 << 12))
    } else {
        let c0 = lax::lt(&w, &bcast(ERFINV64_W_CUTS[0])?)?;
        let c1_cond = lax::lt(&w, &bcast(ERFINV64_W_CUTS[1])?)?;
        let c2 = lax::lt(&w, &bcast(ERFINV64_W_CUTS[2])?)?;
        let c3 = lax::lt(&w, &bcast(ERFINV64_W_CUTS[3])?)?;
        let conds = [c0, c1_cond, c2, c3];
        let sh = pick_chain(&conds, &[0.0, ERFINV64_SHIFTS[0], ERFINV64_SHIFTS[1], ERFINV64_SHIFTS[2], ERFINV64_SHIFTS[3]])?;
        let w_safe = lax::select(&conds[0], &one, &w)?;
        let z = lax::sqrt(&w_safe)?;
        let t = lax::select(&conds[0], &lax::sub(&w, &bcast(0.5 * ERFINV64_W_CUTS[0])?)?, &lax::sub(&z, &sh)?)?;
        let mut acc = pick_chain(&conds, &[NDTRI64_P[0][19], NDTRI64_P[1][19], NDTRI64_P[2][19], NDTRI64_P[3][19], NDTRI64_P[4][19]])?;
        for i in (0..19).rev() {
            let ci = pick_chain(&conds, &[NDTRI64_P[0][i], NDTRI64_P[1][i], NDTRI64_P[2][i], NDTRI64_P[3][i], NDTRI64_P[4][i]])?;
            acc = lax::add(&lax::mul(&acc, &t)?, &ci)?;
        }
        (conds[0].clone(), z, NDTRI64_K_H, w_safe, acc, -(1_i64 << 27))
    };

    let zi = jnp::apply(
        lax::bitcast_convert_type_p(),
        std::slice::from_ref(&c1),
        lax::host_params(vec![("new_dtype", Arc::new(int_dt) as CoreIrValue)]),
    )?;
    let z_h = jnp::apply(
        lax::bitcast_convert_type_p(),
        std::slice::from_ref(&lax::bitwise_and(&zi, &mask_const(mask)?)?),
        lax::host_params(vec![("new_dtype", Arc::new(dt) as CoreIrValue)]),
    )?;
    let z_l = lax::div(&lax::sub(&shift, &lax::mul(&z_h, &z_h)?)?, &lax::add(&c1, &z_h)?)?;
    let k_h_v = bcast(k_h)?;
    let tail_mag = lax::add(&lax::mul(&k_h_v, &z_h)?, &lax::add(&lax::mul(&k_h_v, &z_l)?, &poly)?)?;
    let sign_x = lax::select(&lax::lt(&x, &zero)?, &bcast(-1.0)?, &one)?;
    let res = lax::select(&conds, &lax::mul(&x, &poly)?, &lax::mul(&sign_x, &tail_mag)?)?;

    lax::select(
        &out_of_bounds,
        &bcast(f64::NAN)?,
        &lax::select(
            &lax::eq(&p, &zero)?,
            &bcast(f64::NEG_INFINITY)?,
            &lax::select(&lax::eq(&p, &one)?, &bcast(f64::INFINITY)?, &res)?,
        )?,
    )
}
pub fn ndtri<X: NumpyOperand + ?Sized>(x: &X) -> X::Output {
    X::finish(x.core_value().and_then(|v| ndtri_core(&v)))
}

/// `jax.scipy.special.erf` (`chlo.erf`).
pub fn erf<X: NumpyOperand + ?Sized>(x: &X) -> X::Output {
    X::finish(
        x.core_value()
            .and_then(|v| unary_prim(&v, crate::_src::lax::lax::erf_p())),
    )
}

/// `jax.scipy.special.erfc` (`chlo.erfc`).
pub fn erfc<X: NumpyOperand + ?Sized>(x: &X) -> X::Output {
    X::finish(
        x.core_value()
            .and_then(|v| unary_prim(&v, crate::_src::lax::lax::erfc_p())),
    )
}

/// `jax.scipy.special.erfinv` (`chlo.erf_inv`).
pub fn erfinv<X: NumpyOperand + ?Sized>(x: &X) -> X::Output {
    X::finish(
        x.core_value()
            .and_then(|v| unary_prim(&v, crate::_src::lax::lax::erf_inv_p())),
    )
}

fn promote_real_inexact_dtype(dtypes: &[crate::_src::dtypes::DType]) -> crate::_src::dtypes::DType {
    if dtypes
        .iter()
        .any(|d| *d == crate::_src::dtypes::DType::Float64)
    {
        crate::_src::dtypes::DType::Float64
    } else {
        crate::_src::dtypes::DType::Float32
    }
}

fn special_fconst(
    dt: crate::_src::dtypes::DType,
    shape: &[usize],
    value: f64,
) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::dtypes::DType;
    use crate::_src::lax::lax;
    use crate::_src::ndarray_host::NdArrayStorage;
    let storage = match dt {
        DType::Float64 => NdArrayStorage::F64(vec![value]),
        _ => NdArrayStorage::F32(vec![value as f32]),
    };
    let s = wrap(NdArrayValue::from_storage(vec![], storage).map_err(host_error)?);
    if shape.is_empty() {
        Ok(s)
    } else {
        lax::broadcast_in_dim(&s, shape, &[])
    }
}

fn special_iconst(shape: &[usize], value: i32) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::lax::lax;
    use crate::_src::ndarray_host::NdArrayStorage;
    let s = wrap(NdArrayValue::from_storage(vec![], NdArrayStorage::I32(vec![value])).map_err(host_error)?);
    if shape.is_empty() {
        Ok(s)
    } else {
        lax::broadcast_in_dim(&s, shape, &[])
    }
}

fn special_bconst(shape: &[usize], value: bool) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::lax::lax;
    use crate::_src::ndarray_host::NdArrayStorage;
    let s = wrap(NdArrayValue::from_storage(vec![], NdArrayStorage::Bool(vec![value])).map_err(host_error)?);
    if shape.is_empty() {
        Ok(s)
    } else {
        lax::broadcast_in_dim(&s, shape, &[])
    }
}

fn special_any(pred: &CoreIrValue, shape: &[usize]) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::lax::lax;
    if shape.is_empty() {
        Ok(Arc::clone(pred))
    } else {
        let axes: Vec<usize> = (0..shape.len()).collect();
        lax::reduce_or(pred, &axes)
    }
}

fn special_shaped_aval(
    dt: crate::_src::dtypes::DType,
    shape: &[usize],
) -> crate::_src::core::ShapedArray {
    let dims: Vec<num_bigint::BigInt> = shape
        .iter()
        .map(|&d| num_bigint::BigInt::from(d))
        .collect();
    crate::_src::core::ShapedArray::new(dims, dt, false)
}

fn special_promote_bcast_real(
    operands: &[&CoreIrValue],
    op_name: &str,
) -> Result<(crate::_src::dtypes::DType, Vec<usize>, Vec<CoreIrValue>), CoreIrError> {
    use crate::_src::lax::{eval::host_shape, lax};
    use crate::_src::numpy::lax_numpy as jnp;
    let mut dtypes = Vec::with_capacity(operands.len());
    let mut shapes = Vec::with_capacity(operands.len());
    for &op in operands {
        let dt = jnp::value_dtype(op)?;
        if is_complex_dtype(dt) {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                format!("{op_name} does not support complex-valued inputs."),
            )));
        }
        dtypes.push(dt);
        shapes.push(host_shape(op)?);
    }
    let dt = promote_real_inexact_dtype(&dtypes);
    let shape_refs: Vec<&[usize]> = shapes.iter().map(Vec::as_slice).collect();
    let target = jnp::broadcast_shapes(&shape_refs)?;
    let mut out = Vec::with_capacity(operands.len());
    for ((&op, &cur_dt), s) in operands.iter().zip(dtypes.iter()).zip(shapes.iter()) {
        let casted = if cur_dt == dt {
            Arc::clone(op)
        } else {
            jnp::astype(op, dt)?
        };
        if s == &target {
            out.push(casted);
        } else {
            let dims: Vec<usize> = (target.len() - s.len()..target.len()).collect();
            out.push(lax::broadcast_in_dim(&casted, &target, &dims)?);
        }
    }
    Ok((dt, target, out))
}

fn special_finfo(dt: crate::_src::dtypes::DType) -> (f64, f64, f64) {
    use crate::_src::dtypes::DType;
    if dt == DType::Float64 {
        (f64::EPSILON, f64::MIN_POSITIVE, f64::MAX)
    } else {
        (f32::EPSILON as f64, f32::MIN_POSITIVE as f64, f32::MAX as f64)
    }
}

/// `jax.scipy.special.betainc` via `lentz_thompson_barnett_algorithm` and `lax::while_loop`
/// (`jax/_src/lax/special.py:224-367`).
fn betainc_core(
    a: &CoreIrValue,
    b: &CoreIrValue,
    x: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::api::trace_to_jaxpr;
    use crate::_src::dtypes::DType;
    use crate::_src::lax::lax;
    use crate::_src::numpy::lax_numpy as jnp;

    let (dt, shape, ops) = special_promote_bcast_real(&[a, b, x], "betainc")?;
    let [a0, b0, x0] = [&ops[0], &ops[1], &ops[2]];
    let (eps, tiny, _max) = special_finfo(dt);
    let small = eps * 0.5;
    let num_iterations = if dt == DType::Float32 { 200_i32 } else { 600_i32 };
    let zero = special_fconst(dt, &shape, 0.0)?;
    let one = special_fconst(dt, &shape, 1.0)?;
    let two = special_fconst(dt, &shape, 2.0)?;
    let inf = special_fconst(dt, &shape, f64::INFINITY)?;

    let a_is_zero = lax::bitwise_or(&lax::eq(a0, &zero)?, &lax::eq(b0, &inf)?)?;
    let b_is_zero = lax::bitwise_or(&lax::eq(b0, &zero)?, &lax::eq(a0, &inf)?)?;
    let x_is_zero = lax::eq(x0, &zero)?;
    let x_is_one = lax::eq(x0, &one)?;
    let is_nan = lax::bitwise_or(
        &lax::bitwise_or(&lax::not(&lax::eq(a0, a0)?)?, &lax::not(&lax::eq(b0, b0)?)?)?,
        &lax::not(&lax::eq(x0, x0)?)?,
    )?;
    let result_is_zero = lax::bitwise_or(
        &lax::bitwise_and(&b_is_zero, &lax::not(&x_is_one)?)?,
        &lax::bitwise_and(&a_is_zero, &x_is_zero)?,
    )?;
    let result_is_one = lax::bitwise_or(
        &lax::bitwise_and(&a_is_zero, &lax::not(&x_is_zero)?)?,
        &lax::bitwise_and(&b_is_zero, &x_is_one)?,
    )?;
    let result_is_nan = lax::bitwise_or(
        &lax::bitwise_or(
            &lax::bitwise_or(&lax::lt(a0, &zero)?, &lax::lt(b0, &zero)?)?,
            &lax::bitwise_or(&lax::lt(x0, &zero)?, &lax::gt(x0, &one)?)?,
        )?,
        &lax::bitwise_or(&lax::bitwise_and(&a_is_zero, &b_is_zero)?, &is_nan)?,
    )?;

    let converges_rapidly = lax::lt(x0, &lax::div(&lax::add(a0, &one)?, &lax::add(&lax::add(a0, b0)?, &two)?)?)?;
    let a_sym = lax::select(&converges_rapidly, a0, b0)?;
    let b_sym = lax::select(&converges_rapidly, b0, a0)?;
    let x_sym = lax::select(&converges_rapidly, x0, &lax::sub(&one, x0)?)?;

    // Carry: [iteration(i32[]), unconverged(bool[shape]), c, d, h, a, b, x].
    let f_aval = special_shaped_aval(dt, &shape);
    let b_aval = special_shaped_aval(DType::Bool, &shape);
    let i_aval = special_shaped_aval(DType::Int32, &[]);
    let carry_avals = vec![
        i_aval, b_aval, f_aval.clone(), f_aval.clone(), f_aval.clone(),
        f_aval.clone(), f_aval.clone(), f_aval,
    ];
    let shape_c = shape.clone();
    let (cond_jaxpr, _) = trace_to_jaxpr(
        move |args| {
            let iter_rem = lax::lt(&args[0], &special_iconst(&[], num_iterations)?)?;
            let any_unc = special_any(&args[1], &shape_c)?;
            Ok(vec![lax::bitwise_and(&iter_rem, &any_unc)?])
        },
        &carry_avals,
    )?;
    let shape_b = shape.clone();
    let (body_jaxpr, _) = trace_to_jaxpr(
        move |args| {
            let (iteration, unconverged, c_prev, d_prev, h_prev, a, b, x) = (
                &args[0], &args[1], &args[2], &args[3], &args[4], &args[5], &args[6], &args[7],
            );
            let iter_b = if shape_b.is_empty() {
                Arc::clone(iteration)
            } else {
                lax::broadcast_in_dim(iteration, &shape_b, &[])?
            };
            let i_zero = special_iconst(&shape_b, 0)?;
            let i_one = special_iconst(&shape_b, 1)?;
            let i_two = special_iconst(&shape_b, 2)?;
            let is_even = lax::eq(&lax::rem(&iter_b, &i_two)?, &i_zero)?;
            let is_one = lax::eq(&iter_b, &i_one)?;
            let iter_m1 = lax::sub(&iter_b, &i_one)?;
            let m_int = lax::div(&iter_m1, &i_two)?;
            let m_is_zero = lax::eq(&m_int, &i_zero)?;
            let m = lax::convert_element_type(&m_int, dt)?;
            let f_one = special_fconst(dt, &shape_b, 1.0)?;
            let f_two = special_fconst(dt, &shape_b, 2.0)?;
            let zero_num = lax::div(&lax::mul(&lax::neg(&lax::add(a, b)?)?, x)?, &lax::add(a, &f_one)?)?;
            let a_plus_2m = lax::add(a, &lax::mul(&f_two, &m)?)?;
            let even_num = lax::select(
                &m_is_zero,
                &zero_num,
                &lax::div(
                    &lax::mul(&lax::mul(&lax::neg(&lax::add(a, &m)?)?, &lax::add(&lax::add(a, b)?, &m)?)?, x)?,
                    &lax::mul(&a_plus_2m, &lax::add(&a_plus_2m, &f_one)?)?,
                )?,
            )?;
            let odd_num = lax::div(
                &lax::mul(&lax::mul(&m, &lax::sub(b, &m)?)?, x)?,
                &lax::mul(&lax::sub(&a_plus_2m, &f_one)?, &a_plus_2m)?,
            )?;
            let p_num = lax::select(&is_one, &f_one, &lax::select(&is_even, &even_num, &odd_num)?)?;
            let p_den = lax::select(&lax::eq(&iter_b, &i_zero)?, &special_fconst(dt, &shape_b, 0.0)?, &f_one)?;

            let small_c = special_fconst(dt, &shape_b, small)?;
            let c_raw = lax::add(&p_den, &lax::div(&p_num, c_prev)?)?;
            let c_new = lax::select(&lax::lt(&lax::abs(&c_raw)?, &small_c)?, &small_c, &c_raw)?;
            let d_raw = lax::add(&p_den, &lax::mul(&p_num, d_prev)?)?;
            let d_clamped = lax::select(&lax::lt(&lax::abs(&d_raw)?, &small_c)?, &small_c, &d_raw)?;
            let d_new = lax::reciprocal(&d_clamped)?;
            let delta = lax::mul(&c_new, &d_new)?;
            let h_new = lax::mul(h_prev, &delta)?;
            let tol = lax::ge(&lax::abs(&lax::sub(&delta, &f_one)?)?, &small_c)?;
            Ok(vec![
                lax::add(iteration, &special_iconst(&[], 1)?)?,
                lax::bitwise_and(unconverged, &tol)?,
                lax::select(unconverged, &c_new, c_prev)?,
                lax::select(unconverged, &d_new, d_prev)?,
                lax::select(unconverged, &h_new, h_prev)?,
                Arc::clone(a),
                Arc::clone(b),
                Arc::clone(x),
            ])
        },
        &carry_avals,
    )?;

    let h_init = special_fconst(dt, &shape, small)?;
    let carry = vec![
        special_iconst(&[], 1)?,
        special_bconst(&shape, true)?,
        Arc::clone(&h_init),
        Arc::clone(&zero),
        h_init,
        Arc::clone(&a_sym),
        Arc::clone(&b_sym),
        Arc::clone(&x_sym),
    ];
    let cf_outs = lax::while_loop(&cond_jaxpr, &body_jaxpr, 0, 0, &carry)?;
    let cf = &cf_outs[4];

    let very_small = special_fconst(dt, &shape, tiny * 2.0)?;
    let lbeta_ab_small_a = lax::sub(&jnp::unary(lax::lgamma_p(), &b_sym)?, &jnp::unary(lax::lgamma_p(), &lax::add(&a_sym, &b_sym)?)?)?;
    let lbeta_ab = lax::add(&jnp::unary(lax::lgamma_p(), &a_sym)?, &lbeta_ab_small_a)?;
    let log1p_neg_x = lax::log1p(&lax::neg(&x_sym)?)?;
    let factor_small = lax::exp(&lax::sub(&lax::mul(&log1p_neg_x, &b_sym)?, &lbeta_ab_small_a)?)?;
    let factor_normal = lax::div(
        &lax::exp(&lax::sub(&lax::add(&lax::mul(&lax::log(&x_sym)?, &a_sym)?, &lax::mul(&log1p_neg_x, &b_sym)?)?, &lbeta_ab)?)?,
        &a_sym,
    )?;
    let factor = lax::select(&lax::lt(&a_sym, &very_small)?, &factor_small, &factor_normal)?;
    let res = lax::mul(cf, &factor)?;
    let res = lax::select(&converges_rapidly, &res, &lax::sub(&one, &res)?)?;
    let res = lax::select(&result_is_zero, &zero, &res)?;
    let res = lax::select(&result_is_one, &one, &res)?;
    lax::select(&result_is_nan, &special_fconst(dt, &shape, f64::NAN)?, &res)
}

pub fn betainc<A: NumpyOperand + ?Sized, B: NumpyOperand + ?Sized, X: NumpyOperand + ?Sized>(
    a: &A,
    b: &B,
    x: &X,
) -> A::Output {
    A::finish((|| betainc_core(&a.core_value()?, &b.core_value()?, &x.core_value()?))())
}

fn igamma_series_core(
    ax: &CoreIrValue,
    x: &CoreIrValue,
    a: &CoreIrValue,
    enabled: &CoreIrValue,
    dt: crate::_src::dtypes::DType,
    shape: &[usize],
) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::api::trace_to_jaxpr;
    use crate::_src::dtypes::DType;
    use crate::_src::lax::lax;
    let (eps, _, _) = special_finfo(dt);
    let f_aval = special_shaped_aval(dt, shape);
    let b_aval = special_shaped_aval(DType::Bool, shape);
    // Carry: [enabled, r, c, ans, x].
    let carry_avals = vec![b_aval, f_aval.clone(), f_aval.clone(), f_aval.clone(), f_aval];
    let shape_c = shape.to_vec();
    let (cond_jaxpr, _) = trace_to_jaxpr(
        move |args| Ok(vec![special_any(&args[0], &shape_c)?]),
        &carry_avals,
    )?;
    let shape_b = shape.to_vec();
    let (body_jaxpr, _) = trace_to_jaxpr(
        move |args| {
            let (en, r, c, ans, x) = (&args[0], &args[1], &args[2], &args[3], &args[4]);
            let r_new = lax::add(r, &special_fconst(dt, &shape_b, 1.0)?)?;
            let c_new = lax::mul(c, &lax::div(x, &r_new)?)?;
            let ans_new = lax::add(ans, &c_new)?;
            let cond = lax::bitwise_and(en, &lax::gt(&lax::div(&c_new, &ans_new)?, &special_fconst(dt, &shape_b, eps)?)?)?;
            Ok(vec![
                cond,
                lax::select(en, &r_new, r)?,
                lax::select(en, &c_new, c)?,
                lax::select(en, &ans_new, ans)?,
                Arc::clone(x),
            ])
        },
        &carry_avals,
    )?;
    let one = special_fconst(dt, shape, 1.0)?;
    let carry = vec![Arc::clone(enabled), Arc::clone(a), Arc::clone(&one), one, Arc::clone(x)];
    let outs = lax::while_loop(&cond_jaxpr, &body_jaxpr, 0, 0, &carry)?;
    lax::div(&lax::mul(&outs[3], ax)?, a)
}

fn igammac_cf_core(
    ax: &CoreIrValue,
    x: &CoreIrValue,
    a: &CoreIrValue,
    enabled: &CoreIrValue,
    dt: crate::_src::dtypes::DType,
    shape: &[usize],
) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::api::trace_to_jaxpr;
    use crate::_src::dtypes::DType;
    use crate::_src::lax::lax;
    let (eps, _, _) = special_finfo(dt);
    let f_aval = special_shaped_aval(dt, shape);
    let b_aval = special_shaped_aval(DType::Bool, shape);
    // Carry: [enabled, ans, t, y, z, c, pkm1, qkm1, pkm2, qkm2].
    let carry_avals = vec![
        b_aval, f_aval.clone(), f_aval.clone(), f_aval.clone(), f_aval.clone(),
        f_aval.clone(), f_aval.clone(), f_aval.clone(), f_aval.clone(), f_aval,
    ];
    let shape_c = shape.to_vec();
    let (cond_jaxpr, _) = trace_to_jaxpr(
        move |args| {
            let c_lt = lax::lt(&args[5], &special_fconst(dt, &shape_c, 2000.0)?)?;
            let any_en = special_any(&args[0], &shape_c)?;
            Ok(vec![lax::bitwise_and(&special_any(&c_lt, &shape_c)?, &any_en)?])
        },
        &carry_avals,
    )?;
    let shape_b = shape.to_vec();
    let (body_jaxpr, _) = trace_to_jaxpr(
        move |args| {
            let (en, ans, t, y, z, c, pkm1, qkm1, pkm2, qkm2) = (
                &args[0], &args[1], &args[2], &args[3], &args[4],
                &args[5], &args[6], &args[7], &args[8], &args[9],
            );
            let one = special_fconst(dt, &shape_b, 1.0)?;
            let two = special_fconst(dt, &shape_b, 2.0)?;
            let zero = special_fconst(dt, &shape_b, 0.0)?;
            let eps_v = special_fconst(dt, &shape_b, eps)?;
            let c_new = lax::add(c, &one)?;
            let y_new = lax::add(y, &one)?;
            let z_new = lax::add(z, &two)?;
            let yc = lax::mul(&y_new, &c_new)?;
            let pk = lax::sub(&lax::mul(pkm1, &z_new)?, &lax::mul(pkm2, &yc)?)?;
            let qk = lax::sub(&lax::mul(qkm1, &z_new)?, &lax::mul(qkm2, &yc)?)?;
            let qk_nz = lax::ne(&qk, &zero)?;
            let r = lax::div(&pk, &qk)?;
            let t_new = lax::select(&qk_nz, &lax::abs(&lax::div(&lax::sub(ans, &r)?, &r)?)?, &one)?;
            let ans_new = lax::select(&qk_nz, &r, ans)?;
            let rescale = lax::gt(&lax::abs(&pk)?, &lax::reciprocal(&eps_v)?)?;
            let cond = lax::bitwise_and(en, &lax::gt(&t_new, &eps_v)?)?;
            let sc = |v: &CoreIrValue| lax::select(&rescale, &lax::mul(v, &eps_v)?, v);
            Ok(vec![
                cond,
                lax::select(en, &ans_new, ans)?,
                lax::select(en, &t_new, t)?,
                lax::select(en, &y_new, y)?,
                lax::select(en, &z_new, z)?,
                c_new,
                lax::select(en, &sc(&pk)?, pkm1)?,
                lax::select(en, &sc(&qk)?, qkm1)?,
                lax::select(en, &sc(pkm1)?, pkm2)?,
                lax::select(en, &sc(qkm1)?, qkm2)?,
            ])
        },
        &carry_avals,
    )?;
    let one = special_fconst(dt, shape, 1.0)?;
    let zero = special_fconst(dt, shape, 0.0)?;
    let y = lax::sub(&one, a)?;
    let z = lax::add(&lax::add(x, &y)?, &one)?;
    let pkm2 = Arc::clone(&one);
    let qkm2 = Arc::clone(x);
    let pkm1 = lax::add(x, &one)?;
    let qkm1 = lax::mul(&z, x)?;
    let ans = lax::div(&pkm1, &qkm1)?;
    let carry = vec![Arc::clone(enabled), ans, one, y, z, zero, pkm1, qkm1, pkm2, qkm2];
    let outs = lax::while_loop(&cond_jaxpr, &body_jaxpr, 0, 0, &carry)?;
    lax::mul(&outs[1], ax)
}

fn gammainc_core(a: &CoreIrValue, x: &CoreIrValue, complement: bool) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::lax::lax;
    use crate::_src::numpy::lax_numpy as jnp;
    let op_name = if complement { "gammaincc" } else { "gammainc" };
    let (dt, shape, ops) = special_promote_bcast_real(&[a, x], op_name)?;
    let [a0, x0] = [&ops[0], &ops[1]];
    let (_, _, max_val) = special_finfo(dt);
    let zero = special_fconst(dt, &shape, 0.0)?;
    let one = special_fconst(dt, &shape, 1.0)?;
    let inf = special_fconst(dt, &shape, f64::INFINITY)?;
    let nan = special_fconst(dt, &shape, f64::NAN)?;

    let is_nan = lax::bitwise_or(&lax::not(&lax::eq(a0, a0)?)?, &lax::not(&lax::eq(x0, x0)?)?)?;
    let x_is_inf = lax::eq(x0, &inf)?;
    let a_is_inf = lax::eq(a0, &inf)?;
    let a_is_zero = lax::eq(a0, &zero)?;
    let x_is_zero = lax::eq(x0, &zero)?;
    let domain_error = lax::bitwise_or(
        &lax::bitwise_or(&lax::lt(x0, &zero)?, &lax::lt(a0, &zero)?)?,
        &lax::bitwise_or(
            &lax::bitwise_or(&lax::bitwise_and(&a_is_zero, &x_is_zero)?, &lax::bitwise_and(&a_is_inf, &x_is_inf)?)?,
            &is_nan,
        )?,
    )?;
    let log_ax = lax::sub(&lax::sub(&lax::mul(a0, &lax::log(x0)?)?, x0)?, &jnp::unary(lax::lgamma_p(), a0)?)?;
    let underflow = lax::lt(&log_ax, &special_fconst(dt, &shape, -max_val.ln())?)?;
    let ax = lax::exp(&log_ax)?;

    let out = if complement {
        let use_igamma = lax::bitwise_or(&lax::lt(x0, &one)?, &lax::lt(x0, a0)?)?;
        let disabled = lax::bitwise_or(
            &lax::bitwise_or(&domain_error, &underflow)?,
            &lax::bitwise_or(&x_is_inf, &lax::bitwise_or(&a_is_zero, &a_is_inf)?)?,
        )?;
        let enabled = lax::not(&disabled)?;
        let ig = igamma_series_core(&ax, x0, a0, &lax::bitwise_and(&enabled, &use_igamma)?, dt, &shape)?;
        let cf = igammac_cf_core(&ax, x0, a0, &lax::bitwise_and(&enabled, &lax::not(&use_igamma)?)?, dt, &shape)?;
        let out = lax::select(&use_igamma, &lax::sub(&one, &ig)?, &cf)?;
        let out = lax::select(&a_is_inf, &one, &out)?;
        let out = lax::select(&lax::bitwise_or(&x_is_inf, &a_is_zero)?, &zero, &out)?;
        lax::select(&domain_error, &nan, &out)?
    } else {
        let use_igammac = lax::bitwise_and(&lax::ge(x0, &one)?, &lax::gt(x0, a0)?)?;
        let disabled = lax::bitwise_or(
            &lax::bitwise_or(&x_is_zero, &domain_error)?,
            &lax::bitwise_or(&underflow, &lax::bitwise_or(&x_is_inf, &a_is_inf)?)?,
        )?;
        let enabled = lax::not(&disabled)?;
        let cf = igammac_cf_core(&ax, x0, a0, &lax::bitwise_and(&enabled, &use_igammac)?, dt, &shape)?;
        let ig = igamma_series_core(&ax, x0, a0, &lax::bitwise_and(&enabled, &lax::not(&use_igammac)?)?, dt, &shape)?;
        let out = lax::select(&use_igammac, &lax::sub(&one, &cf)?, &ig)?;
        let out = lax::select(&a_is_inf, &zero, &out)?;
        let out = lax::select(&x_is_zero, &zero, &out)?;
        let out = lax::select(&x_is_inf, &one, &out)?;
        lax::select(&domain_error, &nan, &out)?
    };
    Ok(out)
}

pub fn gammainc<A: NumpyOperand + ?Sized, X: NumpyOperand + ?Sized>(a: &A, x: &X) -> A::Output {
    A::finish((|| gammainc_core(&a.core_value()?, &x.core_value()?, false))())
}

pub fn gammaincc<A: NumpyOperand + ?Sized, X: NumpyOperand + ?Sized>(a: &A, x: &X) -> A::Output {
    A::finish((|| gammainc_core(&a.core_value()?, &x.core_value()?, true))())
}

/// `jax.scipy.special.gamma` for real and complex operands.
fn gamma_core(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    crate::_src::scipy::gamma::gamma(x)
}
pub fn gamma<X: NumpyOperand + ?Sized>(x: &X) -> X::Output {
    X::finish(x.core_value().and_then(|v| gamma_core(&v)))
}

/// `jax.scipy.special.betaln`.
pub fn betaln<A: NumpyOperand + ?Sized, B: NumpyOperand + ?Sized>(a: &A, b: &B) -> A::Output {
    A::finish((|| crate::_src::scipy::betaln::betaln(&a.core_value()?, &b.core_value()?))())
}

fn is_complex_dtype(dtype: crate::_src::dtypes::DType) -> bool {
    matches!(
        dtype,
        crate::_src::dtypes::DType::Complex32
            | crate::_src::dtypes::DType::Complex64
            | crate::_src::dtypes::DType::Complex128
    )
}

/// `jax.scipy.special.gammasgn` via `lax` primitives (`jax/_src/scipy/special.py:91-133`).
pub(crate) fn gammasgn_core(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::dtypes::DType;
    use crate::_src::lax::{eval::host_shape, lax};
    use crate::_src::numpy::lax_numpy as jnp;
    let dt = jnp::value_dtype(x)?;
    if is_complex_dtype(dt) {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "gammasgn does not support complex-valued inputs.",
        )));
    }
    let x = promote_inexact_core(x)?;
    let dt = jnp::value_dtype(&x)?;
    let shape = host_shape(&x)?;
    let bcast = |v: f64| -> Result<CoreIrValue, CoreIrError> {
        let s = scalar_like_dtype(dt, v)?;
        if shape.is_empty() {
            Ok(s)
        } else {
            lax::broadcast_in_dim(&s, &shape, &[])
        }
    };
    let int_dt = match dt {
        DType::Float64 => DType::Int64,
        _ => DType::Int32,
    };
    let zero = bcast(0.0)?;
    let one = bcast(1.0)?;
    let neg_one = bcast(-1.0)?;
    let two = bcast(2.0)?;
    let nan = bcast(f64::NAN)?;
    let zero_i = {
        use crate::_src::ndarray_host::NdArrayStorage;
        let storage = match int_dt {
            DType::Int64 => NdArrayStorage::I64(vec![0]),
            _ => NdArrayStorage::I32(vec![0]),
        };
        let s = wrap(NdArrayValue::from_storage(vec![], storage).map_err(host_error)?);
        if shape.is_empty() {
            s
        } else {
            lax::broadcast_in_dim(&s, &shape, &[])?
        }
    };

    let floor_x = jnp::unary(lax::floor_p(), &x)?;
    let x_neg = lax::lt(&x, &zero)?;
    let is_nan = jnp::binary(lax::ne_p(), &x, &x)?;
    let neg_int_or_nan = jnp::binary(
        lax::or_p(),
        &jnp::binary(lax::and_p(), &x_neg, &jnp::binary(lax::eq_p(), &x, &floor_x)?)?,
        &is_nan,
    )?;
    let rem2 = jnp::binary(lax::rem_p(), &floor_x, &two)?;
    let odd_neg = jnp::binary(lax::and_p(), &x_neg, &jnp::binary(lax::ne_p(), &rem2, &zero)?)?;
    let bits = jnp::apply(
        lax::bitcast_convert_type_p(),
        std::slice::from_ref(&x),
        crate::_src::lax::lax::host_params(vec![("new_dtype", Arc::new(int_dt) as CoreIrValue)]),
    )?;
    let signbit = lax::lt(&bits, &zero_i)?;
    let neg_zero = jnp::binary(lax::and_p(), &jnp::binary(lax::eq_p(), &x, &zero)?, &signbit)?;
    let is_neg = jnp::binary(lax::or_p(), &odd_neg, &neg_zero)?;
    let signed = lax::select(&is_neg, &neg_one, &one)?;
    lax::select(&neg_int_or_nan, &nan, &signed)
}

/// `jax.scipy.special.beta` for real operands (`gammasgn(a)*gammasgn(b)*gammasgn(a+b)*exp(betaln(a, b))`).
fn beta_core(a: &CoreIrValue, b: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::lax::{eval::host_shape, lax};
    use crate::_src::numpy::lax_numpy as jnp;
    let dt_a = jnp::value_dtype(a)?;
    let dt_b = jnp::value_dtype(b)?;
    if is_complex_dtype(dt_a) || is_complex_dtype(dt_b) {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "beta does not support complex-valued inputs.",
        )));
    }
    let dtype = crate::_src::dtypes::to_inexact_dtype(dt_a.max(dt_b));
    let a = if dt_a == dtype { Arc::clone(a) } else { jnp::astype(a, dtype)? };
    let b = if dt_b == dtype { Arc::clone(b) } else { jnp::astype(b, dtype)? };
    let sa = host_shape(&a)?;
    let sb = host_shape(&b)?;
    let target = jnp::broadcast_shapes(&[&sa, &sb])?;
    let bcast_to = |v: &CoreIrValue, s: &[usize]| -> Result<CoreIrValue, CoreIrError> {
        if s == target {
            Ok(Arc::clone(v))
        } else {
            let dims: Vec<usize> = (target.len() - s.len()..target.len()).collect();
            lax::broadcast_in_dim(v, &target, &dims)
        }
    };
    let a = bcast_to(&a, &sa)?;
    let b = bcast_to(&b, &sb)?;
    let sign = lax::mul(
        &lax::mul(&gammasgn_core(&a)?, &gammasgn_core(&b)?)?,
        &gammasgn_core(&lax::add(&a, &b)?)?,
    )?;
    let bl = crate::_src::scipy::betaln::betaln(&a, &b)?;
    lax::mul(&sign, &lax::exp(&bl)?)
}
pub fn beta<A: NumpyOperand + ?Sized, B: NumpyOperand + ?Sized>(a: &A, b: &B) -> A::Output {
    A::finish((|| beta_core(&a.core_value()?, &b.core_value()?))())
}

/// `jax.scipy.special.bessel_i0e` via the 4-region minimax polynomial from
/// `jax/_src/lax/bessel.py` composed of `lax` primitives (no `chlo.bessel_i0e`
/// exists in StableHLO v1.25.3).
fn bessel_i0e_core(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    use crate::_src::dtypes::DType;
    use crate::_src::lax::{eval::host_shape, lax};
    use crate::_src::numpy::lax_numpy as jnp;

    const I0E32_C0_HI: [f32; 4] = [
        f32::from_bits(0x3f800000),
        f32::from_bits(0x3ebc2042),
        f32::from_bits(0x3e37215f),
        f32::from_bits(0x3ecc4000),
    ];
    const I0E32_0_05: [f32; 12] = [
        f32::from_bits(0xa9b00090),
        f32::from_bits(0xbf800000),
        f32::from_bits(0x3f400000),
        f32::from_bits(0xbed55555),
        f32::from_bits(0x3e3aaa96),
        f32::from_bits(0xbd866450),
        f32::from_bits(0x3ca4093d),
        f32::from_bits(0xbbaa67af),
        f32::from_bits(0x3a747bb1),
        f32::from_bits(0x397abf8c),
        f32::from_bits(0xb9cf1169),
        f32::from_bits(0x39290ba3),
    ];
    const I0E32_05_2625: [f32; 12] = [
        f32::from_bits(0x30cd11d6),
        f32::from_bits(0xbe17f4a8),
        f32::from_bits(0x3d9a6167),
        f32::from_bits(0xbd0c75ba),
        f32::from_bits(0x3c5ac5cd),
        f32::from_bits(0xbb92316f),
        f32::from_bits(0x3aa9bd40),
        f32::from_bits(0xb9ad4422),
        f32::from_bits(0x389dbc1a),
        f32::from_bits(0xb7856ca3),
        f32::from_bits(0x3650a7c0),
        f32::from_bits(0xb4cdc604),
    ];
    const I0E32_2625_8: [f32; 12] = [
        f32::from_bits(0xb20273c7),
        f32::from_bits(0xbc942711),
        f32::from_bits(0x3b35e179),
        f32::from_bits(0xb9fbbf56),
        f32::from_bits(0x38b93066),
        f32::from_bits(0xb78d1790),
        f32::from_bits(0x365d3b0b),
        f32::from_bits(0xb525a3fa),
        f32::from_bits(0x33c9f566),
        f32::from_bits(0xb296acee),
        f32::from_bits(0x31b33dfd),
        f32::from_bits(0xb04b79ca),
    ];
    const I0E32_8_INF: [f32; 12] = [
        f32::from_bits(0x378a6797),
        f32::from_bits(0x3d4c4234),
        f32::from_bits(0x3ce5bbf0),
        f32::from_bits(0x3cf3267b),
        f32::from_bits(0x3cf4e9e5),
        f32::from_bits(0x3eae16d1),
        f32::from_bits(0xbff5d88b),
        f32::from_bits(0x4108ecd4),
        f32::from_bits(0x00000000),
        f32::from_bits(0x00000000),
        f32::from_bits(0x00000000),
        f32::from_bits(0x00000000),
    ];
    const I0E64_C0_HI: [f64; 4] = [
        f64::from_bits(0x3ff0000000000000),
        f64::from_bits(0x3fd784084195afe0),
        f64::from_bits(0x3fc6e42bdf5ed0e0),
        f64::from_bits(0x3fd9884530000000),
    ];
    const I0E64_0_05: [f64; 23] = [
        f64::from_bits(0x3b0852e8f195c5ea),
        f64::from_bits(0xbff0000000000000),
        f64::from_bits(0x3fe8000000000000),
        f64::from_bits(0xbfdaaaaaaaaaaaab),
        f64::from_bits(0x3fc75555555555aa),
        f64::from_bits(0xbfb0ccccccccf1c6),
        f64::from_bits(0x3f948888889b893e),
        f64::from_bits(0xbf75ca5cac473847),
        f64::from_bits(0x3f546db86e329400),
        f64::from_bits(0xbf3126a8f93ef0f0),
        f64::from_bits(0x3f0a252c9d721898),
        f64::from_bits(0xbee433256f2f24eb),
        f64::from_bits(0x3edc406d9d8e5471),
        f64::from_bits(0xbef7f8dc4b394213),
        f64::from_bits(0x3f13f29f27bc2ea1),
        f64::from_bits(0xbf2a8690746192bb),
        f64::from_bits(0x3f3bc6b4ca18961b),
        f64::from_bits(0xbf469b153c065173),
        f64::from_bits(0x3f4bfe35429bfdd9),
        f64::from_bits(0xbf4977c76756aa5c),
        f64::from_bits(0x3f400b3ed661c0bb),
        f64::from_bits(0xbf29001d44282778),
        f64::from_bits(0x3f0224d49e804db2),
    ];
    const I0E64_05_2625: [f64; 23] = [
        f64::from_bits(0x3c20b24c8a4cb76e),
        f64::from_bits(0xbfc2fe94f46a410b),
        f64::from_bits(0x3fb34c2cdefe6d9e),
        f64::from_bits(0xbfa18eb98d35f28f),
        f64::from_bits(0x3f8b58bb61bed5ee),
        f64::from_bits(0xbf7245e14876cf8f),
        f64::from_bits(0x3f55374a876455ab),
        f64::from_bits(0xbf35b134d5176a1c),
        f64::from_bits(0x3f13c5c6cc408c5e),
        f64::from_bits(0xbef03d2ef21773d6),
        f64::from_bits(0x3ec840e39d11efd0),
        f64::from_bits(0xbea098d3d03aa8cd),
        f64::from_bits(0x3e74f488d7be07d5),
        f64::from_bits(0xbe488b9574522f37),
        f64::from_bits(0x3e1acd87490059b3),
        f64::from_bits(0xbdebc57ea4f0b0f0),
        f64::from_bits(0x3dbbe748fe18e8fb),
        f64::from_bits(0xbd71d10cb7e06f02),
        f64::from_bits(0xbd6a2f39205b7d49),
        f64::from_bits(0xbd6a0dab2947d373),
        f64::from_bits(0x3d5fcdb13b8deddd),
        f64::from_bits(0x3d41ddc11d862c1b),
        f64::from_bits(0xbd378d5ecbb86ba5),
    ];
    const I0E64_2625_8: [f64; 23] = [
        f64::from_bits(0xbc672cae0f030a24),
        f64::from_bits(0xbf9284e240be66d7),
        f64::from_bits(0x3f66bc08537f4e74),
        f64::from_bits(0xbf3f77c59bd480fa),
        f64::from_bits(0x3f172dce9c24a12a),
        f64::from_bits(0xbef1a6108bca230c),
        f64::from_bits(0x3ecb1701d8ae3b38),
        f64::from_bits(0xbea47a320abca9df),
        f64::from_bits(0x3e7ded2f88fbedec),
        f64::from_bits(0xbe54ddb704516765),
        f64::from_bits(0x3e2b8c06603d94d4),
        f64::from_bits(0xbe01256d426ff690),
        f64::from_bits(0x3dd4198902db0123),
        f64::from_bits(0xbda6319d5510756c),
        f64::from_bits(0x3d771bae6cf83a1c),
        f64::from_bits(0xbd46b82ad49d1625),
        f64::from_bits(0x3d152afb9d9e52df),
        f64::from_bits(0xbce2cd44be7c82ca),
        f64::from_bits(0x3caf5b2d17fa5922),
        f64::from_bits(0xbc77b26f9de2ecba),
        f64::from_bits(0x3c42e68cd7ae7b88),
        f64::from_bits(0xbc12bf65b1309b7f),
        f64::from_bits(0x3bd761c120832b28),
    ];
    const I0E64_8_INF: [f64; 23] = [
        f64::from_bits(0x3e2ea1b282f655fd),
        f64::from_bits(0x3fa9884533d45318),
        f64::from_bits(0x3f9cb94dd99be147),
        f64::from_bits(0x3f9debb1c05a25c9),
        f64::from_bits(0x3fa6e87979c814d4),
        f64::from_bits(0x3fb71129060b93f4),
        f64::from_bits(0x3fd59b2ad406a0cc),
        f64::from_bits(0xc028c98c0374fa5e),
        f64::from_bits(0x40903b50c1e051f2),
        f64::from_bits(0xc0ec99a047684ccb),
        f64::from_bits(0x4142c7d39ee0c2c5),
        f64::from_bits(0xc192ca31dbd7b172),
        f64::from_bits(0x41dd164749f96db4),
        f64::from_bits(0xc22190ffd30425c4),
        f64::from_bits(0x42609c03d188e400),
        f64::from_bits(0xc2988c9c78468f4f),
        f64::from_bits(0x42cc2c74f0321e39),
        f64::from_bits(0xc2f8ca74c5cfc2ac),
        f64::from_bits(0x4320611c5ac2a716),
        f64::from_bits(0xc33f69cb7ac7d98a),
        f64::from_bits(0x43549f9fca298ce8),
        f64::from_bits(0xc36093d0731a4546),
        f64::from_bits(0x43589b237d8e436a),
    ];

    let x = promote_inexact_core(x)?;
    let dt = jnp::value_dtype(&x)?;
    let is_f64 = dt == DType::Float64;
    let shape = host_shape(&x)?;
    let bcast = |v: f64| -> Result<CoreIrValue, CoreIrError> {
        let s = scalar_like_dtype(dt, v)?;
        if shape.is_empty() {
            Ok(s)
        } else {
            lax::broadcast_in_dim(&s, &shape, &[])
        }
    };

    let z = lax::abs(&x)?;
    let in_r0 = lax::le(&z, &bcast(0.5)?)?;
    let in_r1 = lax::le(&z, &bcast(2.625)?)?;
    let in_r2 = lax::le(&z, &bcast(8.0)?)?;
    let safe_z = lax::select(&in_r2, &bcast(8.0)?, &z)?;
    let u = lax::reciprocal(&safe_z)?;
    let pick = |c0: f64, c1: f64, c2: f64, c3: f64| -> Result<CoreIrValue, CoreIrError> {
        let v23 = lax::select(&in_r2, &bcast(c2)?, &bcast(c3)?)?;
        let v123 = lax::select(&in_r1, &bcast(c1)?, &v23)?;
        lax::select(&in_r0, &bcast(c0)?, &v123)
    };
    let s = lax::select(
        &in_r0,
        &z,
        &lax::select(
            &in_r1,
            &lax::sub(&z, &bcast(1.5)?)?,
            &lax::select(&in_r2, &lax::sub(&z, &bcast(5.25)?)?, &u)?,
        )?,
    )?;

    let (c0_hi, p_tail) = if is_f64 {
        let c0 = pick(I0E64_C0_HI[0], I0E64_C0_HI[1], I0E64_C0_HI[2], I0E64_C0_HI[3])?;
        let mut acc = pick(
            I0E64_0_05[22],
            I0E64_05_2625[22],
            I0E64_2625_8[22],
            I0E64_8_INF[22],
        )?;
        for i in (0..22).rev() {
            let c = pick(I0E64_0_05[i], I0E64_05_2625[i], I0E64_2625_8[i], I0E64_8_INF[i])?;
            acc = lax::add(&lax::mul(&acc, &s)?, &c)?;
        }
        (c0, acc)
    } else {
        let c0 = pick(
            I0E32_C0_HI[0] as f64,
            I0E32_C0_HI[1] as f64,
            I0E32_C0_HI[2] as f64,
            I0E32_C0_HI[3] as f64,
        )?;
        let mut acc = pick(
            I0E32_0_05[11] as f64,
            I0E32_05_2625[11] as f64,
            I0E32_2625_8[11] as f64,
            I0E32_8_INF[11] as f64,
        )?;
        for i in (0..11).rev() {
            let c = pick(
                I0E32_0_05[i] as f64,
                I0E32_05_2625[i] as f64,
                I0E32_2625_8[i] as f64,
                I0E32_8_INF[i] as f64,
            )?;
            acc = lax::add(&lax::mul(&acc, &s)?, &c)?;
        }
        (c0, acc)
    };

    // Veltkamp split of r = rsqrt(safe_z) so c0_hi * r_hi is exact without FMA.
    let r = lax::reciprocal(&lax::sqrt(&safe_z)?)?;
    let split_const = bcast(if is_f64 { 134217729.0 } else { 4097.0 })?;
    let t = lax::mul(&r, &split_const)?;
    let r_hi = lax::sub(&t, &lax::sub(&t, &r)?)?;
    let r_lo = lax::sub(&r, &r_hi)?;
    let y_r3 = lax::add(
        &lax::mul(&c0_hi, &r_hi)?,
        &lax::add(&lax::mul(&c0_hi, &r_lo)?, &lax::mul(&p_tail, &r)?)?,
    )?;
    lax::select(&in_r2, &lax::add(&c0_hi, &p_tail)?, &y_r3)
}

pub fn bessel_i0e<X: NumpyOperand + ?Sized>(x: &X) -> X::Output {
    X::finish(x.core_value().and_then(|v| bessel_i0e_core(&v)))
}

/// `jax.scipy.special.bessel_i1e` (`chlo.bessel_i1e`, `jax/_src/scipy/special.py:2626`).
pub fn bessel_i1e<X: NumpyOperand + ?Sized>(x: &X) -> X::Output {
    X::finish(
        x.core_value()
            .and_then(|v| unary_prim(&v, crate::_src::lax::lax::bessel_i1e_p())),
    )
}

// ---------------------------------------------------------------------------
// xlogy / xlog1py / factorial / comb / entr
// ---------------------------------------------------------------------------

use crate::_src::ndarray_host::NdArrayScalar as Scalar;
use crate::numpy::lax_numpy as jnp;

fn f32_scalar(value: f32) -> Result<CoreIrValue, CoreIrError> {
    Ok(Arc::new(NdArrayValue::scalar(Scalar::F32(value)).map_err(host_error)?) as CoreIrValue)
}

fn const_like(x: &CoreIrValue, value: f32) -> Result<CoreIrValue, CoreIrError> {
    let dtype = crate::_src::numpy::lax_numpy::value_dtype(x)?;
    jnp::astype(&f32_scalar(value)?, dtype)
}

fn nan_like(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    const_like(x, f32::NAN)
}

fn inf_like(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    const_like(x, f32::INFINITY)
}

/// `jax.scipy.special.xlogy`: `x * log(y)` with `xlogy(0, y) = 0`, except that
/// a NaN `y` still propagates.
fn xlogy_core(x: &CoreIrValue, y: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let promoted = crate::_src::scipy::stats::promote_args_inexact(&[x, y])?;
    let (x, y) = (&promoted[0], &promoted[1]);
    let product = jnp::multiply(x, &jnp::log(y)?)?;
    let zero_x = jnp::equal(x, &const_like(x, 0.0)?)?;
    let nan_y = jnp::isnan(y)?;
    let nan_case = jnp::where_(&nan_y, &nan_like(x)?, &const_like(x, 0.0)?)?;
    jnp::where_(&zero_x, &nan_case, &product)
}
pub fn xlogy<A: NumpyOperand + ?Sized, B: NumpyOperand + ?Sized>(x: &A, y: &B) -> A::Output {
    A::finish((|| xlogy_core(&x.core_value()?, &y.core_value()?))())
}

/// `jax.scipy.special.xlog1py`: `x * log1p(y)` with `xlog1py(0, y) = 0`.
fn xlog1py_core(x: &CoreIrValue, y: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let promoted = crate::_src::scipy::stats::promote_args_inexact(&[x, y])?;
    let (x, y) = (&promoted[0], &promoted[1]);
    let product = jnp::multiply(x, &jnp::log1p(y)?)?;
    let zero_x = jnp::equal(x, &const_like(x, 0.0)?)?;
    let nan_y = jnp::isnan(y)?;
    let nan_case = jnp::where_(&nan_y, &nan_like(x)?, &const_like(x, 0.0)?)?;
    jnp::where_(&zero_x, &nan_case, &product)
}
pub fn xlog1py<A: NumpyOperand + ?Sized, B: NumpyOperand + ?Sized>(x: &A, y: &B) -> A::Output {
    A::finish((|| xlog1py_core(&x.core_value()?, &y.core_value()?))())
}

/// `jax.scipy.special.factorial` (`exact=True` is a `NotImplementedError`).
fn factorial_core(n: &CoreIrValue, exact: bool) -> Result<CoreIrValue, CoreIrError> {
    if exact {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::NotImplementedError,
            "factorial with exact=True",
        )));
    }
    let promoted = crate::_src::scipy::stats::promote_args_inexact(&[n])?;
    let n = &promoted[0];
    let negative = jnp::less(n, &const_like(n, 0.0)?)?;
    let zero = const_like(n, 0.0)?;
    let one = const_like(n, 1.0)?;
    let safe = jnp::where_(&negative, &zero, n)?;
    let shifted = jnp::add(&safe, &one)?;
    let result = gamma_core(&shifted)?;
    jnp::where_(&negative, &zero, &result)
}
pub fn factorial<X: NumpyOperand + ?Sized>(n: &X, exact: bool) -> X::Output {
    X::finish(n.core_value().and_then(|v| factorial_core(&v, exact)))
}

/// `jax.scipy.special.comb` (`exact` is not a JAX parameter).
fn comb_core(
    n: &CoreIrValue,
    k: &CoreIrValue,
    repetition: bool,
) -> Result<CoreIrValue, CoreIrError> {
    let promoted = crate::_src::scipy::stats::promote_args_inexact(&[n, k])?;
    let (n, k) = (&promoted[0], &promoted[1]);
    if repetition {
        let k_zero = jnp::equal(k, &const_like(k, 0.0)?)?;
        let n_nonneg = jnp::greater_equal(n, &const_like(n, 0.0)?)?;
        let cond = jnp::logical_and(&k_zero, &n_nonneg)?;
        let shifted = jnp::subtract(&jnp::add(n, k)?, &const_like(n, 1.0)?)?;
        let result = comb_core(&shifted, k, false)?;
        return jnp::where_(&cond, &const_like(n, 1.0)?, &result);
    }
    let zero = const_like(n, 0.0)?;
    let one = const_like(n, 1.0)?;
    let k_le_n = jnp::less_equal(k, n)?;
    let n_nonneg = jnp::greater_equal(n, &zero)?;
    let k_nonneg = jnp::greater_equal(k, &zero)?;
    let cond = jnp::logical_and(&jnp::logical_and(&k_le_n, &n_nonneg)?, &k_nonneg)?;
    let safe_n = jnp::where_(&cond, n, &zero)?;
    let safe_k = jnp::where_(&cond, k, &zero)?;
    let log_result = jnp::subtract(
        &jnp::subtract(
            &gammaln_core(&jnp::add(&safe_n, &one)?)?,
            &gammaln_core(&jnp::add(&safe_k, &one)?)?,
        )?,
        &gammaln_core(&jnp::add(&jnp::subtract(&safe_n, &safe_k)?, &one)?)?,
    )?;
    let result = jnp::exp(&log_result)?;
    jnp::where_(&cond, &result, &zero)
}
pub fn comb<A: NumpyOperand + ?Sized, B: NumpyOperand + ?Sized>(
    n: &A,
    k: &B,
    repetition: bool,
) -> A::Output {
    A::finish((|| comb_core(&n.core_value()?, &k.core_value()?, repetition))())
}

/// `jax.scipy.special.entr`.
fn entr_core(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    if is_complex_dtype(crate::_src::numpy::lax_numpy::value_dtype(x)?) {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "entr does not support complex-valued inputs.",
        )));
    }
    let promoted = crate::_src::scipy::stats::promote_args_inexact(&[x])?;
    let x = &promoted[0];
    let is_nan = jnp::isnan(x)?;
    let zero = const_like(x, 0.0)?;
    let negative = jnp::less(x, &zero)?;
    let positive = jnp::greater(x, &zero)?;
    let neg_inf = jnp::negative(&inf_like(x)?)?;
    let entropy = jnp::negative(&jnp::multiply(x, &jnp::log(x)?)?)?;
    let zero_case = jnp::where_(&negative, &neg_inf, &zero)?;
    let res = jnp::where_(&positive, &entropy, &zero_case)?;
    jnp::where_(&is_nan, &nan_like(x)?, &res)
}
pub fn entr<X: NumpyOperand + ?Sized>(x: &X) -> X::Output {
    X::finish(x.core_value().and_then(|v| entr_core(&v)))
}

/// Elementwise `x * ln(y)` returning `0.0` when `x == 0.0`, propagating NaN `y`
/// (`scipy.special.xlogy`).
pub fn xlogy_f64(x: f64, y: f64) -> f64 {
    if y.is_nan() {
        f64::NAN
    } else if x == 0.0 {
        0.0
    } else {
        x * y.ln()
    }
}

/// Elementwise `x * ln(1 + y)` returning `0.0` when `x == 0.0` (`scipy.special.xlog1py`).
pub fn xlog1py_f64(x: f64, y: f64) -> f64 {
    if y.is_nan() {
        f64::NAN
    } else if x == 0.0 {
        0.0
    } else {
        x * y.ln_1p()
    }
}

/// Relative entropy `x * ln(x / y) - x + y` (`scipy.special.kl_div`).
pub fn kl_div_f64(x: f64, y: f64) -> f64 {
    if x.is_nan() || y.is_nan() {
        f64::NAN
    } else if x > 0.0 && y > 0.0 {
        let d = x - y;
        let u = d / y;
        if u.abs() < 0.5 {
            x * u.ln_1p() - d
        } else {
            x * (x / y).ln() - d
        }
    } else if x == 0.0 && y >= 0.0 {
        y
    } else {
        f64::INFINITY
    }
}

/// Huber loss function `scipy.special.huber(delta, r)`.
pub fn huber_f64(delta: f64, r: f64) -> f64 {
    if delta < 0.0 {
        return f64::INFINITY;
    }
    let abs_r = r.abs();
    if abs_r <= delta {
        0.5 * r * r
    } else {
        delta * (abs_r - 0.5 * delta)
    }
}

/// Pseudo-Huber loss `delta^2 * (sqrt(1 + (r/delta)^2) - 1)`.
pub fn pseudo_huber_f64(delta: f64, r: f64) -> f64 {
    if delta <= 0.0 {
        return f64::INFINITY;
    }
    let d2 = delta * delta;
    d2 * ((1.0 + (r / delta).powi(2)).sqrt() - 1.0)
}

/// Names exported by the pinned `jax.scipy.special` facade.
pub const SCIPY_SPECIAL_PUBLIC_EXPORTS: &[&str] = &[
    "bernoulli",
    "bessel_jn",
    "beta",
    "betainc",
    "betaln",
    "boxcox",
    "boxcox1p",
    "comb",
    "dawsn",
    "digamma",
    "entr",
    "erf",
    "erfc",
    "erfcinv",
    "erfcx",
    "erfinv",
    "exp1",
    "expi",
    "expit",
    "expn",
    "factorial",
    "fresnel",
    "gamma",
    "gammainc",
    "gammaincc",
    "gammainccinv",
    "gammaincinv",
    "gammaln",
    "gammasgn",
    "hyp1f1",
    "hyp2f1",
    "i0",
    "i0e",
    "i1",
    "i1e",
    "iv",
    "jn",
    "kl_div",
    "kn",
    "log_ndtr",
    "log_softmax",
    "loggamma",
    "logit",
    "logsumexp",
    "lpmn",
    "lpmn_values",
    "multigammaln",
    "ndtr",
    "ndtri",
    "ndtri_exp",
    "owens_t",
    "poch",
    "polygamma",
    "rel_entr",
    "sici",
    "softmax",
    "spence",
    "sph_harm_y",
    "wofz",
    "xlog1py",
    "xlogy",
    "yn",
    "zeta",
];

pub fn has_special_export(name: &str) -> bool {
    SCIPY_SPECIAL_PUBLIC_EXPORTS.contains(&name)
}

pub fn native_boundary(operation: &'static str) -> CoreIrError {
    CoreIrError::UnsupportedProvider { operation }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::_src::lax::eval::value_as_ndarray_host;

    #[test]
    fn entr_and_xlogy_f64_propagate_nan() {
        let x = Arc::new(NdArrayValue::from_vec_f64(vec![f64::NAN, 0.0])) as CoreIrValue;
        let out = entr(&x).unwrap();
        // With default x64 disabled, JAX 0.12.1 canonicalizes float64 input to float32.
        let crate::_src::ndarray_host::NdArrayStorage::F32(vals) =
            value_as_ndarray_host(&out).unwrap().storage().clone()
        else {
            panic!("expected f32");
        };
        assert!(vals[0].is_nan());
        assert_eq!(vals[1], 0.0);
        assert!(xlogy_f64(0.0, f64::NAN).is_nan());
        assert_eq!(xlogy_f64(0.0, 2.0), 0.0);
    }

    #[test]
    fn betainc_gammainc_gammaincc_domain_boundaries_match_jax() {
        let a = Arc::new(NdArrayValue::from_vec_f64(vec![0.0, 0.0, 1.0, 1.0, 0.0, -1.0])) as CoreIrValue;
        let b = Arc::new(NdArrayValue::from_vec_f64(vec![0.0, 1.0, 0.0, 0.0, 1.0, 1.0])) as CoreIrValue;
        let x = Arc::new(NdArrayValue::from_vec_f64(vec![0.0, 0.0, 0.0, 1.0, 0.5, 0.5])) as CoreIrValue;
        let out = betainc(&a, &b, &x).unwrap();
        let crate::_src::ndarray_host::NdArrayStorage::F64(vals) =
            value_as_ndarray_host(&out).unwrap().storage().clone()
        else {
            panic!("expected f64");
        };
        assert!(vals[0].is_nan());
        assert_eq!(vals[1], 0.0);
        assert_eq!(vals[2], 0.0);
        assert_eq!(vals[3], 1.0);
        assert_eq!(vals[4], 1.0);
        assert!(vals[5].is_nan());

        let ga = Arc::new(NdArrayValue::from_vec_f64(vec![0.0, 0.0, 0.0, 1.0, f64::INFINITY, -1.0]))
            as CoreIrValue;
        let gx = Arc::new(NdArrayValue::from_vec_f64(vec![0.0, 0.5, 1.0, 0.0, 1.0, 1.0]))
            as CoreIrValue;
        let inc = gammainc(&ga, &gx).unwrap();
        let incc = gammaincc(&ga, &gx).unwrap();
        let crate::_src::ndarray_host::NdArrayStorage::F64(inc_v) =
            value_as_ndarray_host(&inc).unwrap().storage().clone()
        else {
            panic!("expected f64");
        };
        let crate::_src::ndarray_host::NdArrayStorage::F64(incc_v) =
            value_as_ndarray_host(&incc).unwrap().storage().clone()
        else {
            panic!("expected f64");
        };
        assert!(inc_v[0].is_nan());
        assert!(inc_v[1].is_nan());
        assert_eq!(inc_v[2], 1.0);
        assert_eq!(inc_v[3], 0.0);
        assert_eq!(inc_v[4], 0.0);
        assert!(inc_v[5].is_nan());

        assert!(incc_v[0].is_nan());
        assert_eq!(incc_v[1], 0.0);
        assert_eq!(incc_v[2], 0.0);
        assert_eq!(incc_v[3], 1.0);
        assert_eq!(incc_v[4], 1.0);
        assert!(incc_v[5].is_nan());
    }

    #[test]
    fn gamma_supports_complex_and_int64_promotion() {
        use num_complex::{Complex32, Complex64};

        let c128 = Arc::new(NdArrayValue::from_vec_c128(vec![
            Complex64::new(0.0, 0.0),
            Complex64::new(-2.0, 0.0),
            Complex64::new(0.25, 0.0),
            Complex64::new(0.5, 1.0),
            Complex64::new(-1.5, 2.0),
        ])) as CoreIrValue;
        let out = gamma(&c128).unwrap();
        let crate::_src::ndarray_host::NdArrayStorage::C128(vals) =
            value_as_ndarray_host(&out).unwrap().storage().clone()
        else {
            panic!("expected c128");
        };
        assert!(vals[0].re.is_nan() && vals[0].im.is_nan());
        assert!(vals[1].re.is_nan() && vals[1].im.is_nan());
        assert!((vals[2].re - 3.6256099082219064).abs() < 1e-12 && vals[2].im.abs() < 1e-12);
        assert!(
            (vals[3].re - 0.30069461726065616).abs() < 1e-12
                && (vals[3].im - (-0.42496787943312353)).abs() < 1e-12
        );
        assert!(
            (vals[4].re - (-0.0018843965411520854)).abs() < 1e-12
                && (vals[4].im - 0.02093272198692182).abs() < 1e-12
        );

        let c64 = Arc::new(NdArrayValue::from_vec_c64(vec![
            Complex32::new(0.5, 1.0),
            Complex32::new(0.0, 0.0),
        ])) as CoreIrValue;
        let out64 = gamma(&c64).unwrap();
        let crate::_src::ndarray_host::NdArrayStorage::C64(vals64) =
            value_as_ndarray_host(&out64).unwrap().storage().clone()
        else {
            panic!("expected c64");
        };
        assert!(
            (vals64[0].re - 0.3006947).abs() < 1e-6 && (vals64[0].im - (-0.42496786)).abs() < 1e-6
        );
        assert!(vals64[1].re.is_nan() && vals64[1].im.is_nan());

        let i64_in = Arc::new(NdArrayValue::from_storage(
            vec![2],
            crate::_src::ndarray_host::NdArrayStorage::I64(vec![0, 5]),
        ).unwrap()) as CoreIrValue;
        let i64_out = gamma(&i64_in).unwrap();
        let crate::_src::ndarray_host::NdArrayStorage::F64(i64_vals) =
            value_as_ndarray_host(&i64_out).unwrap().storage().clone()
        else {
            panic!("expected f64");
        };
        assert!(i64_vals[0].is_infinite() && i64_vals[0].is_sign_positive());
        assert!((i64_vals[1] - 24.0).abs() < 1e-12);
    }
}

/// Public definitions in the pinned upstream internal special module.
pub const SRC_SPECIAL_PUBLIC_EXPORTS: &[&str] = &[
    "gammaln",
    "gammasgn",
    "loggamma",
    "gamma",
    "betaln",
    "factorial",
    "comb",
    "beta",
    "betainc",
    "digamma",
    "gammainc",
    "gammaincc",
    "gammaincinv",
    "gammainccinv",
    "erf",
    "erfc",
    "erfinv",
    "erfcinv",
    "erfcx",
    "dawsn",
    "logit",
    "expit",
    "xlogy",
    "xlog1py",
    "entr",
    "boxcox",
    "boxcox1p",
    "multigammaln",
    "kl_div",
    "rel_entr",
    "wofz",
    "zeta",
    "polygamma",
    "ndtr",
    "ndtri",
    "ndtri_exp",
    "log_ndtr",
    "i0e",
    "i0",
    "i1e",
    "i1",
    "bessel_jn",
    "lpmn",
    "lpmn_values",
    "sph_harm_y",
    "expi",
    "expi_jvp",
    "sici",
    "sici_jvp",
    "expn",
    "exp1",
    "spence",
    "bernoulli",
    "poch",
    "hyp1f1",
    "hyp2f1",
    "owens_t",
    "softmax",
    "log_softmax",
];

pub fn has_src_special_export(name: &str) -> bool {
    SRC_SPECIAL_PUBLIC_EXPORTS.contains(&name)
}
