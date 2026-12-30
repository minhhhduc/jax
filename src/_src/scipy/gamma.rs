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
use crate::_src::lax::double_word::{
    bitcast, exp_f2_mant_exp, f2_add, f2_div, f2_mul, f2_recip, f2_square, fast_two_sum, fconst,
    iconst, log_f2, nan_where, poly_hybrid, scale_f2_pow2, two_prod, Dw, HybridPoly,
};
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
