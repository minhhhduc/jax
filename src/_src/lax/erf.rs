//! Port of `jax/_src/lax/erf.py` (error functions over `f64` and `lax` primitives).

use std::sync::Arc;

use crate::_src::core::{CoreIrError, CoreIrValue};
use crate::_src::dtypes::DType;
use crate::_src::lax::lax;
use crate::_src::numpy::lax_numpy::host_shape;
use crate::_src::ndarray_host::{host_error, NdArrayStorage, NdArrayValue};
use crate::_src::numpy::lax_numpy as jnp;

/// Gauss error function `erf(x)`.
pub fn erf(x: f64) -> f64 {
    so_special::erf(x)
}

/// Complementary error function `erfc(x)`.
pub fn erfc(x: f64) -> f64 {
    so_special::erfc(x)
}

/// Inverse error function `erf_inv(x)`.
pub fn erf_inv(x: f64) -> f64 {
    so_special::erfinv(x)
}

fn promote_inexact_real(x: &CoreIrValue) -> Result<(CoreIrValue, DType, Vec<usize>), CoreIrError> {
    let dt_in = jnp::value_dtype(x)?;
    let target = match dt_in {
        DType::Float32 | DType::Float64 | DType::Complex64 | DType::Complex128 => dt_in,
        DType::Int64 | DType::Uint64 => DType::Float64,
        _ => DType::Float32,
    };
    let x = if dt_in == target {
        Arc::clone(x)
    } else {
        jnp::astype(x, target)?
    };
    let dt = jnp::value_dtype(&x)?;
    let shape = host_shape(&x)?;
    Ok((x, dt, shape))
}

fn scalar_bcast(dt: DType, shape: &[usize], value: f64) -> Result<CoreIrValue, CoreIrError> {
    let storage = match dt {
        DType::Float64 => NdArrayStorage::F64(vec![value]),
        _ => NdArrayStorage::F32(vec![value as f32]),
    };
    let s = Arc::new(NdArrayValue::from_storage(vec![], storage).map_err(host_error)?)
        as CoreIrValue;
    if shape.is_empty() {
        Ok(s)
    } else {
        lax::broadcast_in_dim(&s, shape, &[])
    }
}

/// `ndtr` (`0.5 * erfc(-x / sqrt(2))`, `jax/_src/scipy/special.py:2216`).
pub(crate) fn ndtr_core(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let (x, dt, shape) = promote_inexact_real(x)?;
    let half = scalar_bcast(dt, &shape, 0.5)?;
    let neg_inv_sqrt2 = scalar_bcast(dt, &shape, -std::f64::consts::FRAC_1_SQRT_2)?;
    let scaled = lax::mul(&x, &neg_inv_sqrt2)?;
    let erfc_val = jnp::unary(lax::erfc_p(), &scaled)?;
    lax::mul(&half, &erfc_val)
}

/// Asymptotic `erfcx` for `|x| >= 1` (`jax/_src/lax/erf.py:411-485`).
pub(crate) fn erfcx_large_core(
    ax_in: &CoreIrValue,
    dt: DType,
    shape: &[usize],
) -> Result<CoreIrValue, CoreIrError> {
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

    let bcast = |v: f64| scalar_bcast(dt, shape, v);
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
pub(crate) fn log_ndtr_core(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let (x, dt, shape) = promote_inexact_real(x)?;
    let bcast = |v: f64| scalar_bcast(dt, &shape, v);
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

/// `jax.scipy.special.ndtri` via `erf_inv_core` from `jax/_src/lax/erf.py:1693`.
pub(crate) fn ndtri_core(p: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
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

    let (p, dt, shape) = promote_inexact_real(p)?;
    let int_dt = if dt == DType::Float64 { DType::Int64 } else { DType::Int32 };
    let bcast = |v: f64| scalar_bcast(dt, &shape, v);
    let mask_const = |m: i64| -> Result<CoreIrValue, CoreIrError> {
        let storage = if int_dt == DType::Int64 {
            NdArrayStorage::I64(vec![m])
        } else {
            NdArrayStorage::I32(vec![m as i32])
        };
        let s = Arc::new(NdArrayValue::from_storage(vec![], storage).map_err(host_error)?)
            as CoreIrValue;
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
