//! Port of `jax/_src/scipy/gamma.py`.
//!
//! `gamma_real` composes `jax._src.lax.double_word` primitives with Stirling's
//! asymptotic series and Euler's reflection formula (`_gamma_real_impl`),
//! matching upstream `f32`/`f64` ~1-ULP accuracy on both eager and XLA paths
//! without `so_special::lgamma`.

use std::sync::Arc;

use num_complex::{Complex32, Complex64};

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;
use crate::_src::lax::{eval::{host_shape, value_as_ndarray_host}, lax};
use crate::_src::ndarray_host::{host_error, is_complex_dtype, NdArrayStorage, NdArrayValue};
use crate::_src::numpy::lax_numpy as jnp;

pub use crate::scipy::special::{beta, betainc, betaln, gammainc, gammaincc, gammaln};

const LANCZOS_G: f64 = 7.0;
const LANCZOS_COEFFS: [f64; 9] = [
    0.9999999999998099,
    676.5203681218851,
    -1259.1392167224028,
    771.3234287776531,
    -176.6150291621406,
    12.507343278686905,
    -0.13857109526572012,
    9.984369578019572e-6,
    1.5056327351493116e-7,
];

type Dw = (CoreIrValue, CoreIrValue);

struct HybridPoly {
    lo_deg_hi: &'static [f64],
    lo_deg_lo: &'static [f64],
    hi_deg: &'static [f64],
}

// Constants from `jax/_src/lax/double_word.py`.
const NEG_LNR4_F32: [(f64, f64); 4] = [
    (-0.2231435477733612, -3.540848503291727e-09),
    (-0.0606246218085289, -7.905942393804377e-12),
    (0.06453852355480194, -2.417230859919073e-09),
    (0.28768208622932434, -1.3777543550475002e-08),
];
const NEG_LNR4_F64: [(f64, f64); 4] = [
    (-0.22314355131420976, 9.091270597324799e-18),
    (-0.06062462181643484, -2.6424025938726934e-18),
    (0.06453852113757118, -6.470486661692933e-18),
    (0.2876820724517809, 2.607160616442564e-17),
];
const LOG_POLY_F32: HybridPoly = HybridPoly {
    lo_deg_hi: &[0.6666666865348816],
    lo_deg_lo: &[-1.9868215517249155e-08],
    hi_deg: &[
        0.4000000059604645,
        0.2857142984867096,
        0.22221730649471283,
        0.1832914650440216,
    ],
};
const LOG_POLY_F64: HybridPoly = HybridPoly {
    lo_deg_hi: &[
        0.18181818181818155,
        0.2222222222222222,
        0.2857142857142857,
        0.4,
        0.6666666666666666,
    ],
    lo_deg_lo: &[
        -1.0849770252736922e-17,
        1.2501947479184836e-17,
        1.5860279463478475e-17,
        -2.2204460486792272e-17,
        3.700743415417178e-17,
    ],
    hi_deg: &[
        0.15384615384643138,
        0.13333333316787233,
        0.1176471198512322,
        0.10524956497710565,
        0.09691143935120411,
    ],
};
const EXP_POLY_F32: HybridPoly = HybridPoly {
    lo_deg_hi: &[0.0416666679084301, 0.1666666716337204, 0.5],
    lo_deg_lo: &[
        -1.1221643614334198e-09,
        -4.967094735519595e-09,
        -4.4893255779498986e-13,
    ],
    hi_deg: &[
        0.008333333767950535,
        0.0013888839166611433,
        0.00019841225002892315,
        2.486786979716271e-05,
        2.761756377367419e-06,
    ],
};
const EXP_POLY_F64: HybridPoly = HybridPoly {
    lo_deg_hi: &[0.041666666666666664, 0.16666666666666666, 0.5],
    lo_deg_lo: &[
        2.3112453133981343e-18,
        9.251858662483088e-18,
        2.1072866792986803e-24,
    ],
    hi_deg: &[
        0.008333333333333333,
        0.0013888888888888892,
        0.00019841269841269844,
        2.4801587301575863e-05,
        2.7557319223979163e-06,
        2.7557319251195953e-07,
        2.5052108401445554e-08,
        2.0876723766810705e-09,
        1.6059024297298586e-10,
        1.1490855116406605e-11,
        7.658991821701572e-13,
    ],
};
const LN2_SPLIT_F32: (f64, f64, f64) = (
    0.693145751953125,
    1.4285906217992306e-06,
    1.619850954759361e-11,
);
const LN2_SPLIT_F64: (f64, f64, f64) = (
    0.6931471805598903,
    5.49792301870721e-14,
    1.1612227229362532e-26,
);

// Constants from `jax/_src/scipy/gamma.py`.
const HLN2PI_MHALF_F32: (f64, f64) = (0.418938547372818, -1.4168144879533884e-08);
const HLN2PI_MHALF_F64: (f64, f64) = (0.4189385332046727, 1.6728209650585413e-17);
const STIR_REAL_F32: HybridPoly = HybridPoly {
    lo_deg_hi: &[0.0833333358168602],
    lo_deg_lo: &[-2.4835524747857107e-09],
    hi_deg: &[
        -0.0027777778450399637,
        0.0007936418405734003,
        -0.0005944418953731656,
        0.000808869837783277,
        -0.001249697059392929,
    ],
};
const STIR_REAL_F64: HybridPoly = HybridPoly {
    lo_deg_hi: &[0.0007936507936507933, -0.002777777777777778, 0.08333333333333333],
    lo_deg_lo: &[
        3.316689196962006e-20,
        1.0609560759990016e-19,
        4.625929265202287e-18,
    ],
    hi_deg: &[
        -0.0005952380952376979,
        0.0008417508414713099,
        -0.0019175268010075124,
        0.006410225439100511,
        -0.029545187123491443,
        0.17899168633582968,
        -1.3396758536832984,
        10.561873979935012,
        -57.9286343353279,
    ],
};
const SINC_DIRECT_F32: HybridPoly = HybridPoly {
    lo_deg_hi: &[0.8117424249649048, -1.644934058189392],
    lo_deg_lo: &[8.535201018178284e-11, -8.6580254077262e-09],
    hi_deg: &[
        -0.1907518059015274,
        0.026147661730647087,
        -0.002344642300158739,
        0.00014328490942716599,
    ],
};
const SINC_DIRECT_F64: HybridPoly = HybridPoly {
    lo_deg_hi: &[
        0.0261478478176548,
        -0.19075182412208422,
        0.8117424252833536,
        -1.6449340668482264,
    ],
    lo_deg_lo: &[
        6.310877563167436e-19,
        4.4195868159601715e-18,
        3.5613840315191636e-17,
        -3.0406723503979357e-17,
    ],
    hi_deg: &[
        -0.0023460810354558235,
        0.00014842879303107092,
        -6.9758736616552575e-06,
        2.531217404030389e-07,
        -7.304711754636685e-09,
        1.7165356452629683e-10,
        -3.347381652129664e-12,
        5.3924959290663136e-14,
    ],
};

fn bitcast(v: &CoreIrValue, new_dtype: DType) -> Result<CoreIrValue, CoreIrError> {
    jnp::apply(
        lax::bitcast_convert_type_p(),
        std::slice::from_ref(v),
        lax::host_params(vec![("new_dtype", Arc::new(new_dtype) as CoreIrValue)]),
    )
}

fn fconst(dt: DType, shape: &[usize], value: f64) -> Result<CoreIrValue, CoreIrError> {
    let storage = match dt {
        DType::Float64 => NdArrayStorage::F64(vec![value]),
        _ => NdArrayStorage::F32(vec![value as f32]),
    };
    let s = Arc::new(NdArrayValue::from_storage(vec![], storage).map_err(host_error)?) as CoreIrValue;
    if shape.is_empty() {
        Ok(s)
    } else {
        lax::broadcast_in_dim(&s, shape, &[])
    }
}

fn iconst(int_dt: DType, shape: &[usize], value: i64) -> Result<CoreIrValue, CoreIrError> {
    let storage = match int_dt {
        DType::Int64 => NdArrayStorage::I64(vec![value]),
        _ => NdArrayStorage::I32(vec![value as i32]),
    };
    let s = Arc::new(NdArrayValue::from_storage(vec![], storage).map_err(host_error)?) as CoreIrValue;
    if shape.is_empty() {
        Ok(s)
    } else {
        lax::broadcast_in_dim(&s, shape, &[])
    }
}

fn two_sum(a: &CoreIrValue, b: &CoreIrValue) -> Result<Dw, CoreIrError> {
    let s = lax::add(a, b)?;
    let v = lax::sub(&s, a)?;
    let e = lax::add(&lax::sub(a, &lax::sub(&s, &v)?)?, &lax::sub(b, &v)?)?;
    Ok((s, e))
}

fn fast_two_sum(a: &CoreIrValue, b: &CoreIrValue) -> Result<Dw, CoreIrError> {
    let s = lax::add(a, b)?;
    let e = lax::sub(b, &lax::sub(&s, a)?)?;
    Ok((s, e))
}

fn split_half(a: &CoreIrValue, dt: DType, int_dt: DType, shape: &[usize]) -> Result<Dw, CoreIrError> {
    let ah = if dt == DType::Float32 {
        let ai = bitcast(a, int_dt)?;
        let masked = lax::bitwise_and(&ai, &iconst(int_dt, shape, -(1_i64 << 12))?)?;
        bitcast(&masked, dt)?
    } else {
        let c = lax::mul(&fconst(dt, shape, 134217729.0)?, a)?;
        lax::sub(&c, &lax::sub(&c, a)?)?
    };
    let al = lax::sub(a, &ah)?;
    Ok((ah, al))
}

fn two_prod(a: &CoreIrValue, b: &CoreIrValue, dt: DType, int_dt: DType, shape: &[usize]) -> Result<Dw, CoreIrError> {
    let p = lax::mul(a, b)?;
    let (ah, al) = split_half(a, dt, int_dt, shape)?;
    let (bh, bl) = split_half(b, dt, int_dt, shape)?;
    let e = lax::add(
        &lax::add(
            &lax::add(&lax::sub(&lax::mul(&ah, &bh)?, &p)?, &lax::mul(&ah, &bl)?)?,
            &lax::mul(&al, &bh)?,
        )?,
        &lax::mul(&al, &bl)?,
    )?;
    Ok((p, e))
}

fn f2_square(a0: &CoreIrValue, a1: &CoreIrValue, dt: DType, int_dt: DType, shape: &[usize]) -> Result<Dw, CoreIrError> {
    let p = lax::mul(a0, a0)?;
    let (ah, al) = split_half(a0, dt, int_dt, shape)?;
    let ah_al = lax::mul(&ah, &al)?;
    let e = lax::add(
        &lax::add(&lax::sub(&lax::mul(&ah, &ah)?, &p)?, &lax::add(&ah_al, &ah_al)?)?,
        &lax::mul(&al, &al)?,
    )?;
    let a0_a1 = lax::mul(a0, a1)?;
    fast_two_sum(&p, &lax::add(&e, &lax::add(&a0_a1, &a0_a1)?)?)
}

fn f2_add(a0: &CoreIrValue, a1: &CoreIrValue, b0: &CoreIrValue, b1: &CoreIrValue) -> Result<Dw, CoreIrError> {
    let (s, e) = two_sum(a0, b0)?;
    fast_two_sum(&s, &lax::add(&e, &lax::add(a1, b1)?)?)
}

fn f2_add_ordered(a0: &CoreIrValue, a1: &CoreIrValue, b0: &CoreIrValue, b1: &CoreIrValue) -> Result<Dw, CoreIrError> {
    let (s, e) = fast_two_sum(a0, b0)?;
    fast_two_sum(&s, &lax::add(&e, &lax::add(a1, b1)?)?)
}

fn f2_mul(a0: &CoreIrValue, a1: &CoreIrValue, b0: &CoreIrValue, b1: &CoreIrValue, dt: DType, int_dt: DType, shape: &[usize]) -> Result<Dw, CoreIrError> {
    let (p, e) = two_prod(a0, b0, dt, int_dt, shape)?;
    fast_two_sum(&p, &lax::add(&e, &lax::add(&lax::mul(a0, b1)?, &lax::mul(a1, b0)?)?)?)
}

fn recip_est(b0: &CoreIrValue, dt: DType, shape: &[usize]) -> Result<CoreIrValue, CoreIrError> {
    let mut r = lax::reciprocal(b0)?;
    if dt == DType::Float32 {
        let two = fconst(dt, shape, 2.0)?;
        r = lax::mul(&r, &lax::sub(&two, &lax::mul(b0, &r)?)?)?;
        r = lax::mul(&r, &lax::sub(&two, &lax::mul(b0, &r)?)?)?;
    }
    Ok(r)
}

fn f2_recip(a0: &CoreIrValue, a1: &CoreIrValue, dt: DType, int_dt: DType, shape: &[usize]) -> Result<Dw, CoreIrError> {
    let r = recip_est(a0, dt, shape)?;
    let (p0, e0) = two_prod(a0, &r, dt, int_dt, shape)?;
    let t = lax::mul(
        &r,
        &lax::sub(
            &lax::sub(&lax::sub(&fconst(dt, shape, 1.0)?, &p0)?, &e0)?,
            &lax::mul(a1, &r)?,
        )?,
    )?;
    fast_two_sum(&r, &t)
}

fn f2_div(a0: &CoreIrValue, a1: &CoreIrValue, b0: &CoreIrValue, b1: &CoreIrValue, dt: DType, int_dt: DType, shape: &[usize]) -> Result<Dw, CoreIrError> {
    let r = recip_est(b0, dt, shape)?;
    let q0 = lax::mul(a0, &r)?;
    let (p0, e0) = two_prod(&q0, b0, dt, int_dt, shape)?;
    let q1 = lax::mul(
        &lax::add(
            &lax::sub(&lax::sub(a0, &p0)?, &e0)?,
            &lax::sub(a1, &lax::mul(&q0, b1)?)?,
        )?,
        &r,
    )?;
    fast_two_sum(&q0, &q1)
}

fn poly_hybrid(x0: &CoreIrValue, x1: &CoreIrValue, poly: &HybridPoly, dt: DType, int_dt: DType, shape: &[usize]) -> Result<Dw, CoreIrError> {
    let mut pt = fconst(dt, shape, *poly.hi_deg.last().expect("non-empty hi_deg"))?;
    for &c in poly.hi_deg.iter().rev().skip(1) {
        pt = lax::add(&lax::mul(&pt, x0)?, &fconst(dt, shape, c)?)?;
    }
    let (mut p0, mut p1) = two_prod(&pt, x0, dt, int_dt, shape)?;
    (p0, p1) = f2_add_ordered(
        &fconst(dt, shape, poly.lo_deg_hi[0])?,
        &fconst(dt, shape, poly.lo_deg_lo[0])?,
        &p0,
        &p1,
    )?;
    for (&hi_c, &lo_c) in poly.lo_deg_hi.iter().zip(poly.lo_deg_lo).skip(1) {
        let (m0, m1) = f2_mul(&p0, &p1, x0, x1, dt, int_dt, shape)?;
        (p0, p1) = f2_add_ordered(
            &fconst(dt, shape, hi_c)?,
            &fconst(dt, shape, lo_c)?,
            &m0,
            &m1,
        )?;
    }
    Ok((p0, p1))
}

fn log_f2(z0: &CoreIrValue, z1: &CoreIrValue, iz: &Dw, dt: DType, int_dt: DType, shape: &[usize]) -> Result<Dw, CoreIrError> {
    let zero = fconst(dt, shape, 0.0)?;
    let one = fconst(dt, shape, 1.0)?;
    let two = fconst(dt, shape, 2.0)?;
    let (mant_bits, sqrt2_bits, (ln2_hi, ln2_mid, ln2_lo), neg_lnr, log_poly) =
        if dt == DType::Float32 {
            (23_i64, 0x3F3504F3_i64, LN2_SPLIT_F32, &NEG_LNR4_F32, &LOG_POLY_F32)
        } else {
            (52_i64, 0x3FE6A09E667F3BCD_i64, LN2_SPLIT_F64, &NEG_LNR4_F64, &LOG_POLY_F64)
        };
    let z_bits = bitcast(z0, int_dt)?;
    let s_mant = iconst(int_dt, shape, mant_bits)?;
    let exp_off = lax::shift_right_arithmetic(&lax::sub(&z_bits, &iconst(int_dt, shape, sqrt2_bits)?)?, &s_mant)?;
    let k = lax::convert_element_type(&exp_off, dt)?;
    let m = bitcast(&lax::sub(&z_bits, &lax::shift_left(&exp_off, &s_mant)?)?, dt)?;
    let (mh, ml) = split_half(&m, dt, int_dt, shape)?;

    let b1 = lax::ge(&m, &one)?;
    let b0 = lax::ge(
        &m,
        &lax::select(&b1, &fconst(dt, shape, 1.189207115002721)?, &fconst(dt, shape, 0.8408964152537145)?)?,
    )?;
    let r = lax::select(
        &b1,
        &lax::select(&b0, &fconst(dt, shape, 0.75)?, &fconst(dt, shape, 0.9375)?)?,
        &lax::select(&b0, &fconst(dt, shape, 1.0625)?, &fconst(dt, shape, 1.25)?)?,
    )?;
    let lr_h = lax::select(
        &b1,
        &lax::select(&b0, &fconst(dt, shape, neg_lnr[3].0)?, &fconst(dt, shape, neg_lnr[2].0)?)?,
        &lax::select(&b0, &fconst(dt, shape, neg_lnr[1].0)?, &fconst(dt, shape, neg_lnr[0].0)?)?,
    )?;
    let lr_l = lax::select(
        &b1,
        &lax::select(&b0, &fconst(dt, shape, neg_lnr[3].1)?, &fconst(dt, shape, neg_lnr[2].1)?)?,
        &lax::select(&b0, &fconst(dt, shape, neg_lnr[1].1)?, &fconst(dt, shape, neg_lnr[0].1)?)?,
    )?;
    let (fh, fl) = two_sum(&lax::sub(&lax::mul(&mh, &r)?, &one)?, &lax::mul(&ml, &r)?)?;

    let kln_h = lax::mul(&k, &fconst(dt, shape, ln2_hi)?)?;
    let kln_m = lax::mul(&k, &fconst(dt, shape, ln2_mid)?)?;
    let (kln_s, kln_e0) = fast_two_sum(&kln_h, &kln_m)?;
    let kln_e = lax::add(&kln_e0, &lax::mul(&k, &fconst(dt, shape, ln2_lo)?)?)?;
    let (kln_s, kln_e) = f2_add(&kln_s, &kln_e, &lr_h, &lr_l)?;

    let (d0, d1_0) = fast_two_sum(&two, &fh)?;
    let d1 = lax::add(&d1_0, &fl)?;
    let (s0, s1) = f2_div(&fh, &fl, &d0, &d1, dt, int_dt, shape)?;
    let (w0, w1) = f2_square(&s0, &s1, dt, int_dt, shape)?;
    let (lp0, lp1) = poly_hybrid(&w0, &w1, log_poly, dt, int_dt, shape)?;
    let (lp0, lp1) = f2_mul(&lp0, &lp1, &w0, &w1, dt, int_dt, shape)?;
    let (lp0, lp1) = f2_add_ordered(&two, &zero, &lp0, &lp1)?;
    let (lp0, lp1) = f2_mul(&lp0, &lp1, &s0, &s1, dt, int_dt, shape)?;
    let (zc0, zc1) = f2_mul(z1, &zero, &iz.0, &iz.1, dt, int_dt, shape)?;
    let (lp0, lp1) = f2_add_ordered(&lp0, &lp1, &zc0, &zc1)?;
    f2_add(&kln_s, &kln_e, &lp0, &lp1)
}

fn exp_f2_mant_exp(x0: &CoreIrValue, x1: &CoreIrValue, dt: DType, int_dt: DType, shape: &[usize]) -> Result<(CoreIrValue, CoreIrValue, CoreIrValue), CoreIrError> {
    let zero = fconst(dt, shape, 0.0)?;
    let one = fconst(dt, shape, 1.0)?;
    let ((ln2_hi, ln2_mid, ln2_lo), exp_poly) = if dt == DType::Float32 {
        (LN2_SPLIT_F32, &EXP_POLY_F32)
    } else {
        (LN2_SPLIT_F64, &EXP_POLY_F64)
    };
    let kf = lax::round(&lax::mul(x0, &fconst(dt, shape, 1.4426950408889634)?)?)?;
    let neg_kf = lax::neg(&kf)?;
    let (r0, e0) = two_sum(x0, &lax::mul(&neg_kf, &fconst(dt, shape, ln2_hi)?)?)?;
    let (s1, e1) = two_sum(&e0, &lax::mul(&neg_kf, &fconst(dt, shape, ln2_mid)?)?)?;
    let (r0, t0) = fast_two_sum(&r0, &s1)?;
    let r1 = lax::add(&lax::add(&lax::add(&t0, &e1)?, x1)?, &lax::mul(&neg_kf, &fconst(dt, shape, ln2_lo)?)?)?;
    let (p0, p1) = poly_hybrid(&r0, &r1, exp_poly, dt, int_dt, shape)?;
    let (r2_0, r2_1) = f2_square(&r0, &r1, dt, int_dt, shape)?;
    let (q0, q1) = f2_mul(&r2_0, &r2_1, &p0, &p1, dt, int_dt, shape)?;
    let (o0, o1) = f2_add(&one, &zero, &r0, &r1)?;
    let (eh, el) = f2_add(&o0, &o1, &q0, &q1)?;
    Ok((eh, el, kf))
}

fn scale_f2_pow2(m0: &CoreIrValue, m1: &CoreIrValue, k_int: &CoreIrValue, dt: DType, int_dt: DType, shape: &[usize]) -> Result<CoreIrValue, CoreIrError> {
    let (mant_bits, bias, emin, emax) = if dt == DType::Float32 {
        (23_i64, 127_i64, -126_i64, 127_i64)
    } else {
        (52_i64, 1023_i64, -1022_i64, 1023_i64)
    };
    let s_mant = iconst(int_dt, shape, mant_bits)?;
    let bias_v = iconst(int_dt, shape, bias)?;
    let k_clamped = lax::clamp(&iconst(int_dt, shape, 2 * emin)?, k_int, &iconst(int_dt, shape, 2 * emax)?)?;
    let k1 = lax::clamp(&iconst(int_dt, shape, emin)?, &k_clamped, &iconst(int_dt, shape, emax)?)?;
    let k2 = lax::sub(&k_clamped, &k1)?;
    let pow1 = bitcast(&lax::shift_left(&lax::add(&k1, &bias_v)?, &s_mant)?, dt)?;
    let pow2 = bitcast(&lax::shift_left(&lax::add(&k2, &bias_v)?, &s_mant)?, dt)?;
    lax::mul(&lax::mul(&lax::add(m0, m1)?, &pow2)?, &pow1)
}

fn nan_where(cond: &CoreIrValue, valid: &CoreIrValue, dt: DType, shape: &[usize]) -> Result<CoreIrValue, CoreIrError> {
    let inf_if_nan = lax::select(cond, &fconst(dt, shape, f64::INFINITY)?, &fconst(dt, shape, 0.0)?)?;
    lax::select(cond, &lax::sub(&inf_if_nan, &inf_if_nan)?, valid)
}

fn complex_loggamma_c128(z: Complex64) -> Complex64 {
    let needs_reflection = z.re < 0.5;
    let z_lanczos = if needs_reflection {
        Complex64::new(1.0, 0.0) - z
    } else {
        z
    };
    let zz = z_lanczos - Complex64::new(1.0, 0.0);
    let mut ag = Complex64::new(LANCZOS_COEFFS[0], 0.0);
    for (idx, &coeff) in LANCZOS_COEFFS.iter().enumerate().skip(1) {
        ag += Complex64::new(coeff, 0.0) / (zz + Complex64::new(idx as f64, 0.0));
    }
    let t = zz + Complex64::new(LANCZOS_G + 0.5, 0.0);
    let half_log2pi = Complex64::new(0.5 * (2.0 * std::f64::consts::PI).ln(), 0.0);
    let log_gamma_lanczos =
        half_log2pi + (zz + Complex64::new(0.5, 0.0)) * t.ln() - t + ag.ln();
    if needs_reflection {
        let pi = Complex64::new(std::f64::consts::PI, 0.0);
        pi.ln() - (pi * z).sin().ln() - log_gamma_lanczos
    } else {
        log_gamma_lanczos
    }
}

fn complex_gamma_c128(z: Complex64) -> Complex64 {
    let is_nan = z.re.is_nan() || z.im.is_nan();
    let is_pole = z.im == 0.0 && z.re == z.re.floor() && z.re <= 0.0;
    if is_nan || is_pole {
        return Complex64::new(f64::NAN, f64::NAN);
    }
    complex_loggamma_c128(z).exp()
}

/// Source `gamma_real`: double-word Stirling + Euler reflection over `lax` primitives.
pub fn gamma_real(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let in_dt = jnp::value_dtype(x)?;
    if is_complex_dtype(in_dt) || in_dt == DType::Complex128 {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            "gamma_real does not support complex-valued inputs.",
        )));
    }
    let dt = match in_dt {
        DType::Float64 | DType::Int64 | DType::Uint64 => DType::Float64,
        _ => DType::Float32,
    };
    let x = if in_dt == dt {
        Arc::clone(x)
    } else {
        jnp::astype(x, dt)?
    };
    let shape = host_shape(&x)?;
    let zero = fconst(dt, &shape, 0.0)?;
    let one = fconst(dt, &shape, 1.0)?;
    let two = fconst(dt, &shape, 2.0)?;
    let half = fconst(dt, &shape, 0.5)?;
    let neg_half = fconst(dt, &shape, -0.5)?;
    let neg_one = fconst(dt, &shape, -1.0)?;

    let (
        int_dt,
        mant_bits,
        bias,
        abs_mask,
        inf_bits,
        min_norm_bits,
        mant_mask,
        one_bits,
        x_under,
        x_over,
        n_shifts,
        c_h,
        stir_poly,
        sinc_poly,
    ) = if dt == DType::Float32 {
        (
            DType::Int32,
            23_i64,
            127_i64,
            0x7FFFFFFF_i64,
            0x7F800000_i64,
            0x00800000_i64,
            0x007FFFFF_i64,
            0x3F800000_i64,
            fconst(dt, &shape, -42.5)?,
            fconst(dt, &shape, 36.0)?,
            4_usize,
            HLN2PI_MHALF_F32,
            &STIR_REAL_F32,
            &SINC_DIRECT_F32,
        )
    } else {
        (
            DType::Int64,
            52_i64,
            1023_i64,
            0x7FFFFFFFFFFFFFFF_i64,
            0x7FF0000000000000_i64,
            0x0010000000000000_i64,
            0x000FFFFFFFFFFFFF_i64,
            0x3FF0000000000000_i64,
            fconst(dt, &shape, -190.5)?,
            fconst(dt, &shape, 173.0)?,
            8_usize,
            HLN2PI_MHALF_F64,
            &STIR_REAL_F64,
            &SINC_DIRECT_F64,
        )
    };

    let xi = bitcast(&x, int_dt)?;
    let zero_i = iconst(int_dt, &shape, 0)?;
    let inf_bits_v = iconst(int_dt, &shape, inf_bits)?;
    let abs_bits = lax::bitwise_and(&xi, &iconst(int_dt, &shape, abs_mask)?)?;
    let sign_neg = lax::lt(&xi, &zero_i)?;
    let is_tiny = lax::lt(&abs_bits, &iconst(int_dt, &shape, min_norm_bits)?)?;
    let is_inf = lax::eq(&abs_bits, &inf_bits_v)?;
    let is_nan_in = lax::gt(&abs_bits, &inf_bits_v)?;
    let is_finite_in = lax::lt(&abs_bits, &inf_bits_v)?;
    let not_sign_neg = lax::not(&sign_neg)?;
    let not_tiny = lax::not(&is_tiny)?;

    let is_pos = lax::bitwise_and(&lax::bitwise_and(&not_sign_neg, &not_tiny)?, &lax::ge(&x, &half)?)?;
    let x_clamped = lax::select(&lax::bitwise_or(&is_nan_in, &is_tiny)?, &zero, &lax::clamp(&x_under, &x, &x_over)?)?;
    let x_neg = lax::select(&is_pos, &neg_half, &x_clamped)?;
    let n = lax::round(&x_neg)?;
    let delta = lax::sub(&x_neg, &n)?;
    let ad = lax::abs(&delta)?;

    let x_fin = lax::select(&lax::bitwise_and(&is_finite_in, &not_tiny)?, &x, &zero)?;
    let x_floor = lax::floor(&x_fin)?;
    let is_int = lax::bitwise_and(&is_finite_in, &lax::bitwise_or(&is_tiny, &lax::eq(&x, &x_floor)?)?)?;
    let is_zero_or_neg_int = lax::bitwise_and(&lax::not(&is_pos)?, &is_int)?;

    let ad_bits = bitcast(&ad, int_dt)?;
    let raw_exp = lax::shift_right_logical(&ad_bits, &iconst(int_dt, &shape, mant_bits)?)?;
    let ad_mant = bitcast(
        &lax::bitwise_or(&iconst(int_dt, &shape, one_bits)?, &lax::bitwise_and(&ad_bits, &iconst(int_dt, &shape, mant_mask)?)?)?,
        dt,
    )?;
    let e_ad = lax::sub(&raw_exp, &iconst(int_dt, &shape, bias)?)?;
    let pos_or_pole = lax::bitwise_or(&is_pos, &is_zero_or_neg_int)?;
    let d_factor = lax::select(&pos_or_pole, &one, &ad_mant)?;
    let e_ad_eff = lax::select(&pos_or_pole, &zero_i, &e_ad)?;

    let (yh, yl) = fast_two_sum(&lax::sub(&one, &n)?, &lax::neg(&delta)?)?;
    let z0 = lax::select(&is_pos, &x_clamped, &yh)?;
    let z1 = lax::select(&is_pos, &zero, &yl)?;

    let mut terms: Vec<Dw> = Vec::with_capacity(n_shifts);
    for k in 0..n_shifts {
        if k == 0 {
            terms.push((Arc::clone(&z0), Arc::clone(&z1)));
        } else {
            terms.push(f2_add(&z0, &z1, &fconst(dt, &shape, k as f64)?, &zero)?);
        }
    }
    while terms.len() > 1 {
        let mut next = Vec::with_capacity(terms.len() / 2);
        for pair in terms.chunks_exact(2) {
            next.push(f2_mul(&pair[0].0, &pair[0].1, &pair[1].0, &pair[1].1, dt, int_dt, &shape)?);
        }
        terms = next;
    }
    let (p0, p1) = terms.pop().expect("non-empty product tree");

    let (zs0, zs1) = f2_add(&z0, &z1, &fconst(dt, &shape, n_shifts as f64)?, &zero)?;
    let (iz0, iz1) = f2_recip(&zs0, &zs1, dt, int_dt, &shape)?;
    let (lnz0, lnz1) = log_f2(&zs0, &zs1, &(Arc::clone(&iz0), Arc::clone(&iz1)), dt, int_dt, &shape)?;
    let (lnm1_0, lnm1_1) = f2_add(&lnz0, &lnz1, &neg_one, &zero)?;
    let (zmh0, zmh1) = f2_add(&zs0, &zs1, &neg_half, &zero)?;
    let (acc0, acc1) = f2_mul(&zmh0, &zmh1, &lnm1_0, &lnm1_1, dt, int_dt, &shape)?;
    let (acc0, acc1) = f2_add(&acc0, &acc1, &fconst(dt, &shape, c_h.0)?, &fconst(dt, &shape, c_h.1)?)?;
    let (u0, u1) = f2_square(&iz0, &iz1, dt, int_dt, &shape)?;
    let (sp0, sp1) = poly_hybrid(&u0, &u1, stir_poly, dt, int_dt, &shape)?;
    let (sp0, sp1) = f2_mul(&sp0, &sp1, &iz0, &iz1, dt, int_dt, &shape)?;
    let (acc0, acc1) = f2_add(&acc0, &acc1, &sp0, &sp1)?;

    let (eh, el, kf) = exp_f2_mant_exp(&acc0, &acc1, dt, int_dt, &shape)?;
    let k_int = lax::convert_element_type(&kf, int_dt)?;

    let (w0, w1) = two_prod(&delta, &delta, dt, int_dt, &shape)?;
    let (sc0, sc1) = poly_hybrid(&w0, &w1, sinc_poly, dt, int_dt, &shape)?;
    let (sc0, sc1) = f2_mul(&sc0, &sc1, &w0, &w1, dt, int_dt, &shape)?;
    let (sinc0, sinc1) = f2_add(&one, &zero, &sc0, &sc1)?;
    let (den_neg0, den_neg1) = f2_mul(&d_factor, &zero, &sinc0, &sinc1, dt, int_dt, &shape)?;
    let (den_neg0, den_neg1) = f2_mul(&den_neg0, &den_neg1, &eh, &el, dt, int_dt, &shape)?;

    let (m0, m1) = f2_div(
        &lax::select(&is_pos, &eh, &p0)?,
        &lax::select(&is_pos, &el, &p1)?,
        &lax::select(&is_pos, &p0, &den_neg0)?,
        &lax::select(&is_pos, &p1, &den_neg1)?,
        dt,
        int_dt,
        &shape,
    )?;
    let k_tot = lax::select(&is_pos, &k_int, &lax::sub(&lax::neg(&k_int)?, &e_ad_eff)?)?;
    let mag = scale_f2_pow2(&m0, &m1, &k_tot, dt, int_dt, &shape)?;

    let neg_odd = lax::ne(&lax::rem(&x_floor, &two)?, &zero)?;
    let sign = lax::select(&is_pos, &one, &lax::select(&neg_odd, &neg_one, &one)?)?;
    let res = lax::mul(&sign, &mag)?;
    let res = lax::select(&is_tiny, &lax::reciprocal(&x)?, &res)?;
    let res = lax::select(&lax::bitwise_and(&is_inf, &not_sign_neg)?, &fconst(dt, &shape, f64::INFINITY)?, &res)?;
    let is_nan_out = lax::bitwise_or(
        &lax::bitwise_or(&is_nan_in, &lax::bitwise_and(&is_inf, &sign_neg)?)?,
        &lax::bitwise_and(&lax::bitwise_and(&sign_neg, &is_int)?, &not_tiny)?,
    )?;
    nan_where(&is_nan_out, &res, dt, &shape)
}

/// Compatibility entry point matching `jax.scipy.special.gamma` (real and complex).
/// Complex inputs remain on host Lanczos until a complex `lgamma` primitive exists.
pub fn gamma(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    let in_dt = jnp::value_dtype(x)?;
    if !is_complex_dtype(in_dt) && in_dt != DType::Complex128 {
        return gamma_real(x);
    }
    let input = value_as_ndarray_host(x)?;
    match input.storage() {
        NdArrayStorage::C64(values) => {
            let out: Vec<Complex32> = values
                .iter()
                .map(|&z| {
                    let res = complex_gamma_c128(Complex64::new(f64::from(z.re), f64::from(z.im)));
                    Complex32::new(res.re as f32, res.im as f32)
                })
                .collect();
            let arr = NdArrayValue::from_storage(input.shape().to_vec(), NdArrayStorage::C64(out))
                .map_err(host_error)?;
            Ok(Arc::new(arr) as CoreIrValue)
        }
        NdArrayStorage::C128(values) => {
            let out: Vec<Complex64> = values.iter().map(|&z| complex_gamma_c128(z)).collect();
            let arr = NdArrayValue::from_storage(input.shape().to_vec(), NdArrayStorage::C128(out))
                .map_err(host_error)?;
            Ok(Arc::new(arr) as CoreIrValue)
        }
        _ => gamma_real(x),
    }
}
