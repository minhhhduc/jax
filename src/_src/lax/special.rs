//! Port of `jax/_src/lax/special.py` (special functions over `f64` and `lax` primitives).

use std::sync::Arc;

use crate::_src::api::trace_to_jaxpr;
use crate::_src::core::{CoreIrError, CoreIrValue, ShapedArray, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;
use crate::_src::lax::lax;
use crate::_src::numpy::lax_numpy::host_shape;
use crate::_src::ndarray_host::{host_error, is_complex_dtype, NdArrayStorage, NdArrayValue};
use crate::_src::numpy::lax_numpy as jnp;

pub use crate::_src::lax::bessel::{bessel_i0, bessel_i0e, bessel_i1, bessel_i1e};
pub use crate::_src::lax::digamma::digamma;
pub use crate::_src::lax::erf::{erf, erf_inv, erfc};
pub use crate::_src::lax::lgamma::lgamma;

/// Regularized incomplete beta function `I_x(a, b)`.
pub fn betainc(a: f64, b: f64, x: f64) -> f64 {
    so_special::betainc(a, b, x)
}

/// Regularized lower incomplete gamma function `P(a, x)`.
pub fn igamma(a: f64, x: f64) -> f64 {
    so_special::gammainc(a, x)
}

/// Regularized upper incomplete gamma function `Q(a, x)`.
pub fn igammac(a: f64, x: f64) -> f64 {
    so_special::gammaincc(a, x)
}

fn wrap(array: NdArrayValue) -> CoreIrValue {
    Arc::new(array) as CoreIrValue
}

fn promote_real_inexact_dtype(dtypes: &[DType]) -> DType {
    if dtypes.iter().any(|d| *d == DType::Float64) {
        DType::Float64
    } else {
        DType::Float32
    }
}

fn special_fconst(dt: DType, shape: &[usize], value: f64) -> Result<CoreIrValue, CoreIrError> {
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
    let s = wrap(NdArrayValue::from_storage(vec![], NdArrayStorage::I32(vec![value])).map_err(host_error)?);
    if shape.is_empty() {
        Ok(s)
    } else {
        lax::broadcast_in_dim(&s, shape, &[])
    }
}

fn special_bconst(shape: &[usize], value: bool) -> Result<CoreIrValue, CoreIrError> {
    let s = wrap(NdArrayValue::from_storage(vec![], NdArrayStorage::Bool(vec![value])).map_err(host_error)?);
    if shape.is_empty() {
        Ok(s)
    } else {
        lax::broadcast_in_dim(&s, shape, &[])
    }
}

fn special_any(pred: &CoreIrValue, shape: &[usize]) -> Result<CoreIrValue, CoreIrError> {
    if shape.is_empty() {
        Ok(Arc::clone(pred))
    } else {
        let axes: Vec<usize> = (0..shape.len()).collect();
        lax::reduce_or(pred, &axes)
    }
}

fn special_shaped_aval(dt: DType, shape: &[usize]) -> ShapedArray {
    let dims: Vec<num_bigint::BigInt> = shape.iter().map(|&d| num_bigint::BigInt::from(d)).collect();
    ShapedArray::new(dims, dt, false)
}

fn special_promote_bcast_real(
    operands: &[&CoreIrValue],
    op_name: &str,
) -> Result<(DType, Vec<usize>, Vec<CoreIrValue>), CoreIrError> {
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

fn special_finfo(dt: DType) -> (f64, f64, f64) {
    if dt == DType::Float64 {
        (f64::EPSILON, f64::MIN_POSITIVE, f64::MAX)
    } else {
        (f32::EPSILON as f64, f32::MIN_POSITIVE as f64, f32::MAX as f64)
    }
}

/// `regularized_incomplete_beta_impl` via `lentz_thompson_barnett_algorithm` and `lax::while_loop`
/// (`jax/_src/lax/special.py:224-367`).
pub(crate) fn betainc_core(
    a: &CoreIrValue,
    b: &CoreIrValue,
    x: &CoreIrValue,
) -> Result<CoreIrValue, CoreIrError> {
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

    let converges_rapidly = lax::lt(
        x0,
        &lax::div(&lax::add(a0, &one)?, &lax::add(&lax::add(a0, b0)?, &two)?)?,
    )?;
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
    let lbeta_ab_small_a = lax::sub(
        &jnp::unary(lax::lgamma_p(), &b_sym)?,
        &jnp::unary(lax::lgamma_p(), &lax::add(&a_sym, &b_sym)?)?,
    )?;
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

/// Mode for `_igamma_series` / `_igammac_continued_fraction` (`jax/_src/lax/special.py:369-372`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum IgammaMode {
    Value,
    Derivative,
    SampleDerivative,
}

/// `_igamma_series` (`jax/_src/lax/special.py:381-425`).
fn igamma_series_core(
    ax: &CoreIrValue,
    x: &CoreIrValue,
    a: &CoreIrValue,
    enabled: &CoreIrValue,
    dt: DType,
    shape: &[usize],
    mode: IgammaMode,
    dlogax_da: Option<&CoreIrValue>,
) -> Result<CoreIrValue, CoreIrError> {
    let (eps, _, _) = special_finfo(dt);
    let f_aval = special_shaped_aval(dt, shape);
    let b_aval = special_shaped_aval(DType::Bool, shape);
    // Carry: [enabled, r, c, ans, x, dc_da, dans_da].
    let carry_avals = vec![
        b_aval,
        f_aval.clone(),
        f_aval.clone(),
        f_aval.clone(),
        f_aval.clone(),
        f_aval.clone(),
        f_aval,
    ];
    let shape_c = shape.to_vec();
    let (cond_jaxpr, _) = trace_to_jaxpr(
        move |args| Ok(vec![special_any(&args[0], &shape_c)?]),
        &carry_avals,
    )?;
    let shape_b = shape.to_vec();
    let (body_jaxpr, _) = trace_to_jaxpr(
        move |args| {
            let (en, r, c, ans, x, dc_da, dans_da) = (
                &args[0], &args[1], &args[2], &args[3], &args[4], &args[5], &args[6],
            );
            let r_new = lax::add(r, &special_fconst(dt, &shape_b, 1.0)?)?;
            let x_over_r = lax::div(x, &r_new)?;
            let dc_da_new = lax::sub(
                &lax::mul(dc_da, &x_over_r)?,
                &lax::div(&lax::mul(c, x)?, &lax::mul(&r_new, &r_new)?)?,
            )?;
            let dans_da_new = lax::add(dans_da, &dc_da_new)?;
            let c_new = lax::mul(c, &x_over_r)?;
            let ans_new = lax::add(ans, &c_new)?;
            let eps_v = special_fconst(dt, &shape_b, eps)?;
            let step_gt_eps = if mode == IgammaMode::Value {
                lax::gt(&lax::div(&c_new, &ans_new)?, &eps_v)?
            } else {
                lax::gt(&lax::abs(&lax::div(&dc_da_new, &dans_da_new)?)?, &eps_v)?
            };
            let cond = lax::bitwise_and(en, &step_gt_eps)?;
            Ok(vec![
                cond,
                lax::select(en, &r_new, r)?,
                lax::select(en, &c_new, c)?,
                lax::select(en, &ans_new, ans)?,
                Arc::clone(x),
                lax::select(en, &dc_da_new, dc_da)?,
                lax::select(en, &dans_da_new, dans_da)?,
            ])
        },
        &carry_avals,
    )?;
    let one = special_fconst(dt, shape, 1.0)?;
    let zero = special_fconst(dt, shape, 0.0)?;
    let carry = vec![
        Arc::clone(enabled),
        Arc::clone(a),
        Arc::clone(&one),
        one,
        Arc::clone(x),
        Arc::clone(&zero),
        zero,
    ];
    let outs = lax::while_loop(&cond_jaxpr, &body_jaxpr, 0, 0, &carry)?;
    let ans = &outs[3];
    let dans_da = &outs[6];
    match mode {
        IgammaMode::Value => lax::div(&lax::mul(ans, ax)?, a),
        IgammaMode::Derivative => {
            let dlog = dlogax_da.ok_or_else(|| {
                CoreIrError::Source(SourceError::new(
                    SourceErrorClass::ValueError,
                    "dlogax_da is required for IgammaMode::Derivative",
                ))
            })?;
            lax::div(&lax::mul(ax, &lax::add(&lax::mul(ans, dlog)?, dans_da)?)?, a)
        }
        IgammaMode::SampleDerivative => {
            let dlog = dlogax_da.ok_or_else(|| {
                CoreIrError::Source(SourceError::new(
                    SourceErrorClass::ValueError,
                    "dlogax_da is required for IgammaMode::SampleDerivative",
                ))
            })?;
            lax::div(
                &lax::mul(&lax::neg(&lax::add(dans_da, &lax::mul(ans, dlog)?)?)?, x)?,
                a,
            )
        }
    }
}

/// `_igammac_continued_fraction` (`jax/_src/lax/special.py:469-568`).
/// Keeps the iteration counter `c` scalar (`shape = []`) to match upstream `cond_fn`.
fn igammac_cf_core(
    ax: &CoreIrValue,
    x: &CoreIrValue,
    a: &CoreIrValue,
    enabled: &CoreIrValue,
    dt: DType,
    shape: &[usize],
    mode: IgammaMode,
    dlogax_da: Option<&CoreIrValue>,
) -> Result<CoreIrValue, CoreIrError> {
    let (eps, _, _) = special_finfo(dt);
    let f_aval = special_shaped_aval(dt, shape);
    let s_aval = special_shaped_aval(dt, &[]);
    let b_aval = special_shaped_aval(DType::Bool, shape);
    // Carry: [enabled, ans, t, y, z, c([]), pkm1, qkm1, pkm2, qkm2,
    //         dpkm2_da, dqkm2_da, dpkm1_da, dqkm1_da, dans_da].
    let carry_avals = vec![
        b_aval,
        f_aval.clone(),
        f_aval.clone(),
        f_aval.clone(),
        f_aval.clone(),
        s_aval,
        f_aval.clone(),
        f_aval.clone(),
        f_aval.clone(),
        f_aval.clone(),
        f_aval.clone(),
        f_aval.clone(),
        f_aval.clone(),
        f_aval.clone(),
        f_aval,
    ];
    let shape_c = shape.to_vec();
    let (cond_jaxpr, _) = trace_to_jaxpr(
        move |args| {
            let c_lt = lax::lt(&args[5], &special_fconst(dt, &[], 2000.0)?)?;
            let any_en = special_any(&args[0], &shape_c)?;
            Ok(vec![lax::bitwise_and(&c_lt, &any_en)?])
        },
        &carry_avals,
    )?;
    let shape_b = shape.to_vec();
    let (body_jaxpr, _) = trace_to_jaxpr(
        move |args| {
            let (
                en, ans, t, y, z, c, pkm1, qkm1, pkm2, qkm2,
                dpkm2_da, dqkm2_da, dpkm1_da, dqkm1_da, dans_da,
            ) = (
                &args[0], &args[1], &args[2], &args[3], &args[4],
                &args[5], &args[6], &args[7], &args[8], &args[9],
                &args[10], &args[11], &args[12], &args[13], &args[14],
            );
            let one = special_fconst(dt, &shape_b, 1.0)?;
            let two = special_fconst(dt, &shape_b, 2.0)?;
            let zero = special_fconst(dt, &shape_b, 0.0)?;
            let eps_v = special_fconst(dt, &shape_b, eps)?;
            let c_new = lax::add(c, &special_fconst(dt, &[], 1.0)?)?;
            let c_b = if shape_b.is_empty() {
                Arc::clone(&c_new)
            } else {
                lax::broadcast_in_dim(&c_new, &shape_b, &[])?
            };
            let y_new = lax::add(y, &one)?;
            let z_new = lax::add(z, &two)?;
            let yc = lax::mul(&y_new, &c_b)?;
            let pk = lax::sub(&lax::mul(pkm1, &z_new)?, &lax::mul(pkm2, &yc)?)?;
            let qk = lax::sub(&lax::mul(qkm1, &z_new)?, &lax::mul(qkm2, &yc)?)?;
            let qk_nz = lax::ne(&qk, &zero)?;
            let r = lax::div(&pk, &qk)?;
            let t_new = lax::select(&qk_nz, &lax::abs(&lax::div(&lax::sub(ans, &r)?, &r)?)?, &one)?;
            let ans_new = lax::select(&qk_nz, &r, ans)?;

            let dpk_da = lax::add(
                &lax::sub(&lax::sub(&lax::mul(dpkm1_da, &z_new)?, pkm1)?, &lax::mul(dpkm2_da, &yc)?)?,
                &lax::mul(pkm2, &c_b)?,
            )?;
            let dqk_da = lax::add(
                &lax::sub(&lax::sub(&lax::mul(dqkm1_da, &z_new)?, qkm1)?, &lax::mul(dqkm2_da, &yc)?)?,
                &lax::mul(qkm2, &c_b)?,
            )?;
            let dans_da_new = lax::select(
                &qk_nz,
                &lax::div(&lax::sub(&dpk_da, &lax::mul(&ans_new, &dqk_da)?)?, &qk)?,
                dans_da,
            )?;
            let grad_cond = lax::select(&qk_nz, &lax::abs(&lax::sub(&dans_da_new, dans_da)?)?, &one)?;

            let rescale = lax::gt(&lax::abs(&pk)?, &lax::reciprocal(&eps_v)?)?;
            let step_gt_eps = if mode == IgammaMode::Value {
                lax::gt(&t_new, &eps_v)?
            } else {
                lax::gt(&grad_cond, &eps_v)?
            };
            let cond = lax::bitwise_and(en, &step_gt_eps)?;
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
                lax::select(en, &sc(dpkm1_da)?, dpkm2_da)?,
                lax::select(en, &sc(dqkm1_da)?, dqkm2_da)?,
                lax::select(en, &sc(&dpk_da)?, dpkm1_da)?,
                lax::select(en, &sc(&dqk_da)?, dqkm1_da)?,
                lax::select(en, &dans_da_new, dans_da)?,
            ])
        },
        &carry_avals,
    )?;
    let one = special_fconst(dt, shape, 1.0)?;
    let zero = special_fconst(dt, shape, 0.0)?;
    let zero_c = special_fconst(dt, &[], 0.0)?;
    let y = lax::sub(&one, a)?;
    let z = lax::add(&lax::add(x, &y)?, &one)?;
    let pkm2 = Arc::clone(&one);
    let qkm2 = Arc::clone(x);
    let pkm1 = lax::add(x, &one)?;
    let qkm1 = lax::mul(&z, x)?;
    let ans = lax::div(&pkm1, &qkm1)?;
    let dpkm2_da = Arc::clone(&zero);
    let dqkm2_da = Arc::clone(&zero);
    let dpkm1_da = zero;
    let dqkm1_da = lax::neg(x)?;
    let dans_da = lax::div(&lax::sub(&dpkm1_da, &lax::mul(&ans, &dqkm1_da)?)?, &qkm1)?;
    let carry = vec![
        Arc::clone(enabled),
        ans,
        one,
        y,
        z,
        zero_c,
        pkm1,
        qkm1,
        pkm2,
        qkm2,
        dpkm2_da,
        dqkm2_da,
        dpkm1_da,
        dqkm1_da,
        dans_da,
    ];
    let outs = lax::while_loop(&cond_jaxpr, &body_jaxpr, 0, 0, &carry)?;
    let ans = &outs[1];
    let dans_da = &outs[14];
    match mode {
        IgammaMode::Value => lax::mul(ans, ax),
        IgammaMode::Derivative => {
            let dlog = dlogax_da.ok_or_else(|| {
                CoreIrError::Source(SourceError::new(
                    SourceErrorClass::ValueError,
                    "dlogax_da is required for IgammaMode::Derivative",
                ))
            })?;
            lax::mul(ax, &lax::add(&lax::mul(ans, dlog)?, dans_da)?)
        }
        IgammaMode::SampleDerivative => {
            let dlog = dlogax_da.ok_or_else(|| {
                CoreIrError::Source(SourceError::new(
                    SourceErrorClass::ValueError,
                    "dlogax_da is required for IgammaMode::SampleDerivative",
                ))
            })?;
            lax::neg(&lax::mul(&lax::add(dans_da, &lax::mul(ans, dlog)?)?, x)?)
        }
    }
}

/// `igamma_impl` / `igammac_impl` from `jax/_src/lax/special.py:420-605`.
pub(crate) fn gammainc_core(
    a: &CoreIrValue,
    x: &CoreIrValue,
    complement: bool,
) -> Result<CoreIrValue, CoreIrError> {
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
        let ig = igamma_series_core(
            &ax, x0, a0, &lax::bitwise_and(&enabled, &use_igamma)?, dt, &shape, IgammaMode::Value, None,
        )?;
        let cf = igammac_cf_core(
            &ax, x0, a0, &lax::bitwise_and(&enabled, &lax::not(&use_igamma)?)?, dt, &shape, IgammaMode::Value, None,
        )?;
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
        let cf = igammac_cf_core(
            &ax, x0, a0, &lax::bitwise_and(&enabled, &use_igammac)?, dt, &shape, IgammaMode::Value, None,
        )?;
        let ig = igamma_series_core(
            &ax, x0, a0, &lax::bitwise_and(&enabled, &lax::not(&use_igammac)?)?, dt, &shape, IgammaMode::Value, None,
        )?;
        let out = lax::select(&use_igammac, &lax::sub(&one, &cf)?, &ig)?;
        let out = lax::select(&a_is_inf, &zero, &out)?;
        let out = lax::select(&x_is_zero, &zero, &out)?;
        let out = lax::select(&x_is_inf, &one, &out)?;
        lax::select(&domain_error, &nan, &out)?
    };
    Ok(out)
}

/// Shared implementation of `igamma_grad_a_impl` and `random_gamma_grad_impl`
/// (`jax/_src/lax/special.py:607-650`).
fn igamma_grad_core(
    a: &CoreIrValue,
    x: &CoreIrValue,
    mode: IgammaMode,
    op_name: &str,
) -> Result<CoreIrValue, CoreIrError> {
    let (dt, shape, ops) = special_promote_bcast_real(&[a, x], op_name)?;
    let [a0, x0] = [&ops[0], &ops[1]];
    let (_, _, max_val) = special_finfo(dt);
    let zero = special_fconst(dt, &shape, 0.0)?;
    let one = special_fconst(dt, &shape, 1.0)?;
    let nan = special_fconst(dt, &shape, f64::NAN)?;

    let is_nan = lax::bitwise_or(&lax::not(&lax::eq(a0, a0)?)?, &lax::not(&lax::eq(x0, x0)?)?)?;
    let x_is_zero = lax::eq(x0, &zero)?;
    let domain_error = lax::bitwise_or(&lax::lt(x0, &zero)?, &lax::le(a0, &zero)?)?;
    let use_igammac = lax::bitwise_and(&lax::gt(x0, &one)?, &lax::gt(x0, a0)?)?;
    let log_x = lax::log(x0)?;
    let log_ax = lax::sub(&lax::sub(&lax::mul(a0, &log_x)?, x0)?, &jnp::unary(lax::lgamma_p(), a0)?)?;
    let underflow = lax::lt(&log_ax, &special_fconst(dt, &shape, -max_val.ln())?)?;
    let ax = lax::exp(&log_ax)?;
    let disabled = lax::bitwise_or(
        &lax::bitwise_or(&lax::bitwise_or(&x_is_zero, &domain_error)?, &underflow)?,
        &is_nan,
    )?;
    let enabled = lax::not(&disabled)?;
    let dlogax_da = lax::sub(
        &log_x,
        &jnp::unary(lax::digamma_p(), &lax::select(&use_igammac, a0, &lax::add(a0, &one)?)?)?,
    )?;
    let cf = igammac_cf_core(
        &ax, x0, a0, &lax::bitwise_and(&enabled, &use_igammac)?, dt, &shape, mode, Some(&dlogax_da),
    )?;
    let ig = igamma_series_core(
        &ax, x0, a0, &lax::bitwise_and(&enabled, &lax::not(&use_igammac)?)?, dt, &shape, mode, Some(&dlogax_da),
    )?;
    let out = lax::select(&use_igammac, &lax::neg(&cf)?, &ig)?;
    let out = lax::select(&x_is_zero, &zero, &out)?;
    lax::select(&lax::bitwise_or(&domain_error, &is_nan)?, &nan, &out)
}

/// `igamma_grad_a_impl` (`jax/_src/lax/special.py:607-627`).
pub fn igamma_grad_a_core(a: &CoreIrValue, x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    igamma_grad_core(a, x, IgammaMode::Derivative, "igamma_grad_a")
}

/// `random_gamma_grad_impl` (`jax/_src/lax/special.py:629-650`).
pub fn random_gamma_grad_core(a: &CoreIrValue, x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    igamma_grad_core(a, x, IgammaMode::SampleDerivative, "random_gamma_grad")
}
