//! Core XLA/StableHLO primitive wrappers and transform rules from `jax._src.lax.lax`.

use std::sync::{Arc, LazyLock};

use super::super::ad_util::{self, Zero};
use super::super::array::{Array, ArrayData, array_val};
use super::super::core::{
    AbstractValueRef, CoreIrError, CoreIrValue, JaxprParams, Primitive, PrimitiveCallback,
    PrimitiveRef, ShapedArray, SourceError, SourceErrorClass,
};
use super::super::dtypes::{DType, DTypeKind};
use super::super::interpreters::ad::{
    self, AdProvider, GradAccum, JvpRule, UndefinedPrimal, defbilinear, defjvp, defjvp2,
    deflinear2, is_undefined_primal, is_zero, p2tz_core, register_jvp, register_transpose,
};
use super::super::interpreters::batching::{
    BatchDim, bdim_at_front, bind_batch_primitive_with_parent, defvectorized,
    register_fancy_batcher,
};
use super::utils::{
    align_lax_binary_arrays, broadcasting_shape_rule, canonicalize_axis, check_same_dtypes,
    complex_real_part_dtype, core_to_array, def_lax_broadcasting, empty_params, extract_avals,
    lax_bind, lax_bind_with_parent, make_complex_dtype, make_params, shaped_out,
    typed_array_from_f64, unbox_bool_param, unbox_dtype_param, unbox_usize_param,
    unbox_usize_vec_param,
};

// ---------------------------------------------------------------------------
// High-precision scalar erf / erfc helpers (no libm dependency assumptions)
// ---------------------------------------------------------------------------

fn erf_f64(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x.is_infinite() {
        return x.signum();
    }
    let ax = x.abs();
    if ax <= 2.5 {
        // Convergent Taylor series: erf(x) = (2 / sqrt(pi)) * sum_{n=0}^inf (-1)^n * x^(2n+1) / (n! * (2n+1))
        let two_over_sqrt_pi = 2.0 / std::f64::consts::PI.sqrt();
        let x2 = ax * ax;
        let mut term = ax;
        let mut sum = ax;
        for n in 1..64 {
            term *= -x2 / (n as f64);
            let contrib = term / ((2 * n + 1) as f64);
            sum += contrib;
            if contrib.abs() <= sum.abs() * 1e-16 {
                break;
            }
        }
        let val = (two_over_sqrt_pi * sum).clamp(-1.0, 1.0);
        if x < 0.0 { -val } else { val }
    } else {
        1.0 - erfc_f64(x)
    }
}

fn erfc_f64(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x == f64::INFINITY {
        return 0.0;
    }
    if x == f64::NEG_INFINITY {
        return 2.0;
    }
    if x < 0.0 {
        return 2.0 - erfc_f64(-x);
    }
    if x <= 2.5 {
        return 1.0 - erf_f64(x);
    }
    // Modified Lentz continued fraction for erfc(x) = exp(-x^2) / sqrt(pi) * CF
    let tiny = 1e-300_f64;
    let eps = 1e-16_f64;
    let mut b = x + 0.5 / x;
    let mut c = 1.0 / tiny;
    let mut d = 1.0 / b;
    let mut h = d;
    for i in 1..100 {
        let an = -(i as f64) * ((i as f64) - 0.5);
        b += 2.0;
        d = an * d + b;
        if d.abs() < tiny {
            d = tiny;
        }
        c = b + an / c;
        if c.abs() < tiny {
            c = tiny;
        }
        d = 1.0 / d;
        let delta = d * c;
        h *= delta;
        if (delta - 1.0).abs() <= eps {
            break;
        }
    }
    // Actually Lentz on 1 / (x + (1/2)/(x + 1/(x + (3/2)/...))):
    // Standard form uses b_0 = x, a_k = k/2, b_k = x for all k >= 1.
    let mut b_std = x;
    let mut c_std = b_std;
    if c_std.abs() < tiny {
        c_std = tiny;
    }
    let mut d_std = 0.0_f64;
    let mut f_std = c_std;
    for k in 1..200 {
        let ak = 0.5 * (k as f64);
        b_std = x;
        d_std = b_std + ak * d_std;
        if d_std.abs() < tiny {
            d_std = tiny;
        }
        c_std = b_std + ak / c_std;
        if c_std.abs() < tiny {
            c_std = tiny;
        }
        d_std = 1.0 / d_std;
        let delta = c_std * d_std;
        f_std *= delta;
        if (delta - 1.0).abs() <= eps {
            break;
        }
    }
    let _ = h;
    (-x * x).exp() / (std::f64::consts::PI.sqrt() * f_std)
}

// ---------------------------------------------------------------------------
// Complex & Real Array Math Helpers
// ---------------------------------------------------------------------------

#[inline]
fn c_add(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] + b[0], a[1] + b[1]]
}

#[inline]
fn c_sub(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] - b[0], a[1] - b[1]]
}

#[inline]
fn c_mul(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
}

#[inline]
fn c_div(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    let denom = b[0] * b[0] + b[1] * b[1];
    [
        (a[0] * b[0] + a[1] * b[1]) / denom,
        (a[1] * b[0] - a[0] * b[1]) / denom,
    ]
}

#[inline]
fn c_exp(a: [f64; 2]) -> [f64; 2] {
    let r = a[0].exp();
    [r * a[1].cos(), r * a[1].sin()]
}

#[inline]
fn c_ln(a: [f64; 2]) -> [f64; 2] {
    [a[0].hypot(a[1]).ln(), a[1].atan2(a[0])]
}

#[inline]
fn c_sqrt(a: [f64; 2]) -> [f64; 2] {
    if a[1] == 0.0 && a[0] >= 0.0 {
        return [a[0].sqrt(), 0.0];
    }
    let r = a[0].hypot(a[1]);
    let re = ((r + a[0]) * 0.5).max(0.0).sqrt();
    let im = ((r - a[0]) * 0.5).max(0.0).sqrt().copysign(a[1]);
    [re, im]
}

#[inline]
fn c_sin(a: [f64; 2]) -> [f64; 2] {
    [a[0].sin() * a[1].cosh(), a[0].cos() * a[1].sinh()]
}

#[inline]
fn c_cos(a: [f64; 2]) -> [f64; 2] {
    [a[0].cos() * a[1].cosh(), -a[0].sin() * a[1].sinh()]
}

#[inline]
fn c_sinh(a: [f64; 2]) -> [f64; 2] {
    [a[0].sinh() * a[1].cos(), a[0].cosh() * a[1].sin()]
}

#[inline]
fn c_cosh(a: [f64; 2]) -> [f64; 2] {
    [a[0].cosh() * a[1].cos(), a[0].sinh() * a[1].sin()]
}

#[inline]
fn c_pow(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    if b[0] == 0.0 && b[1] == 0.0 {
        return [1.0, 0.0];
    }
    if a[0] == 0.0 && a[1] == 0.0 && b[1] == 0.0 && b[0] > 0.0 {
        return [0.0, 0.0];
    }
    c_exp(c_mul(b, c_ln(a)))
}

#[derive(Clone, Copy)]
enum UnaryOutDtype {
    Same,
    RealPartOfComplex,
    AlwaysBool,
}

fn unary_impl_from_f64_c128(
    out_dtype_rule: UnaryOutDtype,
    real_fn: fn(f64) -> f64,
    complex_fn: Option<fn([f64; 2]) -> [f64; 2]>,
    int_fn: Option<fn(i64) -> i64>,
) -> PrimitiveCallback {
    Arc::new(move |args, _params| {
        if args.len() != 1 {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::TypeError,
                "unary lax op expects 1 argument",
            )));
        }
        let x = core_to_array(&args[0])?;
        let out_dtype = match out_dtype_rule {
            UnaryOutDtype::Same => x.dtype(),
            UnaryOutDtype::RealPartOfComplex => complex_real_part_dtype(x.dtype()),
            UnaryOutDtype::AlwaysBool => DType::Bool,
        };
        let data = if out_dtype_rule as u8 == UnaryOutDtype::AlwaysBool as u8 {
            let vals = x.data().to_c128_vec();
            let flags: Vec<bool> = vals
                .into_iter()
                .map(|[r, i]| r.is_finite() && i.is_finite())
                .collect();
            ArrayData::Bool(flags)
        } else if x.dtype().kind() == DTypeKind::ComplexFloating {
            let cf = complex_fn.ok_or_else(|| {
                CoreIrError::Source(SourceError::new(
                    SourceErrorClass::TypeError,
                    format!("unary op does not support complex dtype {:?}", x.dtype()),
                ))
            })?;
            let out_c: Vec<[f64; 2]> = x.data().to_c128_vec().into_iter().map(cf).collect();
            ArrayData::from_c128_vec(&out_c, out_dtype).map_err(CoreIrError::Source)?
        } else if matches!(
            x.dtype().kind(),
            DTypeKind::SignedInteger | DTypeKind::UnsignedInteger
        ) {
            if let Some(infn) = int_fn {
                let out_i: Vec<i64> = x.data().to_i64_vec().into_iter().map(infn).collect();
                ArrayData::from_i64_vec(&out_i, out_dtype).map_err(CoreIrError::Source)?
            } else {
                let out_f: Vec<f64> = x.data().to_f64_vec().into_iter().map(real_fn).collect();
                ArrayData::from_f64_vec(&out_f, out_dtype).map_err(CoreIrError::Source)?
            }
        } else {
            let out_f: Vec<f64> = x.data().to_f64_vec().into_iter().map(real_fn).collect();
            ArrayData::from_f64_vec(&out_f, out_dtype).map_err(CoreIrError::Source)?
        };
        Array::from_data(x.shape().to_vec(), out_dtype, x.weak_type(), data)
            .map(array_val)
            .map_err(CoreIrError::Source)
    })
}

fn unary_abs_eval(out_dtype_rule: UnaryOutDtype) -> PrimitiveCallback {
    Arc::new(move |args, _params| {
        let avals = extract_avals(args)?;
        if avals.len() != 1 {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::TypeError,
                "unary lax op abstract_eval expects 1 argument",
            )));
        }
        let a = &avals[0];
        let dtype = match out_dtype_rule {
            UnaryOutDtype::Same => a.dtype(),
            UnaryOutDtype::RealPartOfComplex => complex_real_part_dtype(a.dtype()),
            UnaryOutDtype::AlwaysBool => DType::Bool,
        };
        Ok(shaped_out(ShapedArray::new(
            a.shape().to_vec(),
            dtype,
            a.weak_type(),
        )))
    })
}

#[derive(Clone, Copy)]
enum BinaryKind {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Pow,
    Max,
    Min,
    Atan2,
    Complex,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    BitwiseAnd,
    BitwiseOr,
    BitwiseXor,
    ShiftLeft,
    ShiftRightArith,
    ShiftRightLogic,
}

fn eval_binary_impl(name: &'static str, kind: BinaryKind) -> PrimitiveCallback {
    Arc::new(move |args, _params| {
        if args.len() != 2 {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::TypeError,
                format!("{name} expects 2 arguments"),
            )));
        }
        let (ba, bb, out_shape, in_dtype, weak) =
            align_lax_binary_arrays(name, &args[0], &args[1])?;
        let is_cmp = matches!(
            kind,
            BinaryKind::Eq
                | BinaryKind::Ne
                | BinaryKind::Lt
                | BinaryKind::Le
                | BinaryKind::Gt
                | BinaryKind::Ge
        );
        let out_dtype = match kind {
            BinaryKind::Complex => make_complex_dtype(in_dtype).map_err(CoreIrError::Source)?,
            _ if is_cmp => DType::Bool,
            _ => in_dtype,
        };
        let data = if matches!(
            kind,
            BinaryKind::BitwiseAnd
                | BinaryKind::BitwiseOr
                | BinaryKind::BitwiseXor
                | BinaryKind::ShiftLeft
                | BinaryKind::ShiftRightArith
                | BinaryKind::ShiftRightLogic
        ) {
            if in_dtype == DType::Bool {
                let va = ba.data().to_bool_vec();
                let vb = bb.data().to_bool_vec();
                let res: Vec<bool> = va
                    .into_iter()
                    .zip(vb)
                    .map(|(a, b)| match kind {
                        BinaryKind::BitwiseAnd => a & b,
                        BinaryKind::BitwiseOr => a | b,
                        BinaryKind::BitwiseXor => a ^ b,
                        _ => false,
                    })
                    .collect();
                ArrayData::Bool(res)
            } else if in_dtype.kind() == DTypeKind::UnsignedInteger {
                let va = ba.data().to_u64_vec();
                let vb = bb.data().to_u64_vec();
                let res: Vec<u64> = va
                    .into_iter()
                    .zip(vb)
                    .map(|(a, b)| match kind {
                        BinaryKind::BitwiseAnd => a & b,
                        BinaryKind::BitwiseOr => a | b,
                        BinaryKind::BitwiseXor => a ^ b,
                        BinaryKind::ShiftLeft => a.checked_shl(b as u32).unwrap_or(0),
                        BinaryKind::ShiftRightArith | BinaryKind::ShiftRightLogic => {
                            a.checked_shr(b as u32).unwrap_or(0)
                        }
                        _ => 0,
                    })
                    .collect();
                ArrayData::from_u64_vec(&res, out_dtype).map_err(CoreIrError::Source)?
            } else {
                let va = ba.data().to_i64_vec();
                let vb = bb.data().to_i64_vec();
                let res: Vec<i64> = va
                    .into_iter()
                    .zip(vb)
                    .map(|(a, b)| match kind {
                        BinaryKind::BitwiseAnd => a & b,
                        BinaryKind::BitwiseOr => a | b,
                        BinaryKind::BitwiseXor => a ^ b,
                        BinaryKind::ShiftLeft => a.checked_shl(b as u32).unwrap_or(0),
                        BinaryKind::ShiftRightArith => a
                            .checked_shr(b as u32)
                            .unwrap_or(if a < 0 { -1 } else { 0 }),
                        BinaryKind::ShiftRightLogic => {
                            ((a as u64).checked_shr(b as u32).unwrap_or(0)) as i64
                        }
                        _ => 0,
                    })
                    .collect();
                ArrayData::from_i64_vec(&res, out_dtype).map_err(CoreIrError::Source)?
            }
        } else if in_dtype.kind() == DTypeKind::ComplexFloating {
            let va = ba.data().to_c128_vec();
            let vb = bb.data().to_c128_vec();
            if is_cmp {
                let res: Vec<bool> = va
                    .into_iter()
                    .zip(vb)
                    .map(|(a, b)| match kind {
                        BinaryKind::Eq => a == b,
                        BinaryKind::Ne => a != b,
                        BinaryKind::Lt => (a[0], a[1]) < (b[0], b[1]),
                        BinaryKind::Le => (a[0], a[1]) <= (b[0], b[1]),
                        BinaryKind::Gt => (a[0], a[1]) > (b[0], b[1]),
                        BinaryKind::Ge => (a[0], a[1]) >= (b[0], b[1]),
                        _ => false,
                    })
                    .collect();
                ArrayData::Bool(res)
            } else {
                let res: Vec<[f64; 2]> = va
                    .into_iter()
                    .zip(vb)
                    .map(|(a, b)| match kind {
                        BinaryKind::Add => c_add(a, b),
                        BinaryKind::Sub => c_sub(a, b),
                        BinaryKind::Mul => c_mul(a, b),
                        BinaryKind::Div => c_div(a, b),
                        BinaryKind::Pow => c_pow(a, b),
                        BinaryKind::Max => {
                            if (a[0], a[1]) >= (b[0], b[1]) {
                                a
                            } else {
                                b
                            }
                        }
                        BinaryKind::Min => {
                            if (a[0], a[1]) <= (b[0], b[1]) {
                                a
                            } else {
                                b
                            }
                        }
                        _ => [f64::NAN, f64::NAN],
                    })
                    .collect();
                ArrayData::from_c128_vec(&res, out_dtype).map_err(CoreIrError::Source)?
            }
        } else if matches!(
            in_dtype.kind(),
            DTypeKind::SignedInteger | DTypeKind::UnsignedInteger | DTypeKind::Bool
        ) && !matches!(kind, BinaryKind::Complex | BinaryKind::Atan2)
        {
            let va = ba.data().to_i64_vec();
            let vb = bb.data().to_i64_vec();
            if is_cmp {
                let res: Vec<bool> = va
                    .into_iter()
                    .zip(vb)
                    .map(|(a, b)| match kind {
                        BinaryKind::Eq => a == b,
                        BinaryKind::Ne => a != b,
                        BinaryKind::Lt => a < b,
                        BinaryKind::Le => a <= b,
                        BinaryKind::Gt => a > b,
                        BinaryKind::Ge => a >= b,
                        _ => false,
                    })
                    .collect();
                ArrayData::Bool(res)
            } else {
                let res: Vec<i64> = va
                    .into_iter()
                    .zip(vb)
                    .map(|(a, b)| match kind {
                        BinaryKind::Add => a.wrapping_add(b),
                        BinaryKind::Sub => a.wrapping_sub(b),
                        BinaryKind::Mul => a.wrapping_mul(b),
                        BinaryKind::Div => a.checked_div(b).unwrap_or(0),
                        BinaryKind::Rem => a.checked_rem(b).unwrap_or(0),
                        BinaryKind::Pow => {
                            if b < 0 {
                                0
                            } else {
                                a.wrapping_pow(b as u32)
                            }
                        }
                        BinaryKind::Max => a.max(b),
                        BinaryKind::Min => a.min(b),
                        _ => 0,
                    })
                    .collect();
                ArrayData::from_i64_vec(&res, out_dtype).map_err(CoreIrError::Source)?
            }
        } else {
            let va = ba.data().to_f64_vec();
            let vb = bb.data().to_f64_vec();
            if is_cmp {
                let res: Vec<bool> = va
                    .into_iter()
                    .zip(vb)
                    .map(|(a, b)| match kind {
                        BinaryKind::Eq => a == b,
                        BinaryKind::Ne => a != b,
                        BinaryKind::Lt => a < b,
                        BinaryKind::Le => a <= b,
                        BinaryKind::Gt => a > b,
                        BinaryKind::Ge => a >= b,
                        _ => false,
                    })
                    .collect();
                ArrayData::Bool(res)
            } else if matches!(kind, BinaryKind::Complex) {
                let res: Vec<[f64; 2]> = va.into_iter().zip(vb).map(|(r, i)| [r, i]).collect();
                ArrayData::from_c128_vec(&res, out_dtype).map_err(CoreIrError::Source)?
            } else {
                let res: Vec<f64> = va
                    .into_iter()
                    .zip(vb)
                    .map(|(a, b)| match kind {
                        BinaryKind::Add => a + b,
                        BinaryKind::Sub => a - b,
                        BinaryKind::Mul => a * b,
                        BinaryKind::Div => a / b,
                        BinaryKind::Rem => a % b,
                        BinaryKind::Pow => a.powf(b),
                        BinaryKind::Max => {
                            if a.is_nan() {
                                a
                            } else if b.is_nan() {
                                b
                            } else {
                                a.max(b)
                            }
                        }
                        BinaryKind::Min => {
                            if a.is_nan() {
                                a
                            } else if b.is_nan() {
                                b
                            } else {
                                a.min(b)
                            }
                        }
                        BinaryKind::Atan2 => a.atan2(b),
                        _ => f64::NAN,
                    })
                    .collect();
                ArrayData::from_f64_vec(&res, out_dtype).map_err(CoreIrError::Source)?
            }
        };
        Array::from_data(out_shape, out_dtype, weak, data)
            .map(array_val)
            .map_err(CoreIrError::Source)
    })
}

fn binary_abstract_eval(name: &'static str, kind: BinaryKind) -> PrimitiveCallback {
    let is_cmp = matches!(
        kind,
        BinaryKind::Eq
            | BinaryKind::Ne
            | BinaryKind::Lt
            | BinaryKind::Le
            | BinaryKind::Gt
            | BinaryKind::Ge
    );
    Arc::new(move |args, _params| {
        let avals = extract_avals(args)?;
        if avals.len() != 2 {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::TypeError,
                format!("{name} abstract_eval expects 2 arguments"),
            )));
        }
        check_same_dtypes(name, &[&avals[0], &avals[1]]).map_err(CoreIrError::Source)?;
        let out_shape =
            broadcasting_shape_rule(name, &[&avals[0], &avals[1]]).map_err(CoreIrError::Source)?;
        let out_dtype = match kind {
            BinaryKind::Complex => {
                make_complex_dtype(avals[0].dtype()).map_err(CoreIrError::Source)?
            }
            _ if is_cmp => DType::Bool,
            _ => avals[0].dtype(),
        };
        let weak = avals[0].weak_type() && avals[1].weak_type();
        Ok(shaped_out(ShapedArray::new(out_shape, out_dtype, weak)))
    })
}

fn build_unary_prim(
    name: &'static str,
    out_dtype_rule: UnaryOutDtype,
    real_fn: fn(f64) -> f64,
    complex_fn: Option<fn([f64; 2]) -> [f64; 2]>,
    int_fn: Option<fn(i64) -> i64>,
) -> Primitive {
    let p = Primitive::new(name);
    p.def_impl(unary_impl_from_f64_c128(
        out_dtype_rule,
        real_fn,
        complex_fn,
        int_fn,
    ));
    p.def_abstract_eval(unary_abs_eval(out_dtype_rule));
    defvectorized(&p);
    p
}

fn build_binary_prim(name: &'static str, kind: BinaryKind) -> Primitive {
    let p = Primitive::new(name);
    p.def_impl(eval_binary_impl(name, kind));
    p.def_abstract_eval(binary_abstract_eval(name, kind));
    def_lax_broadcasting(&p);
    p
}

// ---------------------------------------------------------------------------
// AD Helpers shared across rules
// ---------------------------------------------------------------------------

pub(crate) fn ad_aval_ref(
    val: &CoreIrValue,
    provider: &dyn AdProvider,
) -> Result<AbstractValueRef, CoreIrError> {
    if let Some(up) = val.downcast_ref::<UndefinedPrimal>() {
        return Ok(up.aval.clone());
    }
    if let Some(acc) = val.downcast_ref::<GradAccum>() {
        return Ok(acc.aval());
    }
    ad::typeof_core(provider, val)
}

pub(crate) fn ad_aval_shaped(
    val: &CoreIrValue,
    provider: &dyn AdProvider,
) -> Result<ShapedArray, CoreIrError> {
    let aval = ad_aval_ref(val, provider)?;
    aval.downcast_ref::<ShapedArray>().cloned().ok_or_else(|| {
        CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            "expected ShapedArray in lax AD rule",
        ))
    })
}

pub(crate) fn unbroadcast_ct(
    parent: Option<&CoreIrValue>,
    ct: CoreIrValue,
    target_shape: &[usize],
    provider: &dyn AdProvider,
) -> Result<CoreIrValue, CoreIrError> {
    let ct_aval = ad_aval_shaped(&ct, provider)?;
    let ct_shape = ct_aval.shape();
    if ct_shape == target_shape {
        return Ok(ct);
    }
    if target_shape.is_empty() {
        let axes: Vec<usize> = (0..ct_shape.len()).collect();
        if axes.is_empty() {
            return Ok(ct);
        }
        let params = make_params(vec![("axes", Arc::new(axes))]);
        return lax_bind_with_parent(parent, reduce_sum_p(), &[ct], &params, provider);
    }
    if ct_shape.len() == target_shape.len() {
        let reduce_axes: Vec<usize> = target_shape
            .iter()
            .zip(ct_shape.iter())
            .enumerate()
            .filter_map(|(i, (&t, &c))| (t == 1 && c != 1).then_some(i))
            .collect();
        let summed = if reduce_axes.is_empty() {
            ct
        } else {
            let params = make_params(vec![("axes", Arc::new(reduce_axes))]);
            lax_bind_with_parent(parent, reduce_sum_p(), &[ct], &params, provider)?
        };
        let summed_aval = ad_aval_shaped(&summed, provider)?;
        if summed_aval.shape() == target_shape {
            return Ok(summed);
        }
        let r_params = make_params(vec![("new_sizes", Arc::new(target_shape.to_vec()))]);
        return lax_bind_with_parent(parent, reshape_p(), &[summed], &r_params, provider);
    }
    Ok(ct)
}

fn zeros_like_val(
    val: &CoreIrValue,
    provider: &dyn AdProvider,
) -> Result<CoreIrValue, CoreIrError> {
    let aval = ad_aval_ref(val, provider)?;
    ad_util::zeros_like_aval(&aval, provider)
}

fn scalar_const_like(
    val: &CoreIrValue,
    c: f64,
    provider: &dyn AdProvider,
) -> Result<CoreIrValue, CoreIrError> {
    let sh = ad_aval_shaped(val, provider)?;
    Ok(typed_array_from_f64(&[], sh.dtype(), c))
}

// Helper constructors for compact AD definitions
fn reg_unary_jvp(
    prim: &Primitive,
    deriv: impl Fn(
        Option<&CoreIrValue>,
        CoreIrValue,
        CoreIrValue,
        &dyn AdProvider,
    ) -> Result<CoreIrValue, CoreIrError>
    + Send
    + Sync
    + 'static,
) {
    defjvp(
        prim,
        vec![Some(Arc::new(move |parent, dx, primals, _params, prov| {
            deriv(parent, dx, Arc::clone(&primals[0]), prov)
        }))],
    );
}

fn reg_unary_jvp2(
    prim: &Primitive,
    deriv: impl Fn(
        Option<&CoreIrValue>,
        CoreIrValue,
        CoreIrValue,
        &dyn AdProvider,
    ) -> Result<CoreIrValue, CoreIrError>
    + Send
    + Sync
    + 'static,
) {
    defjvp2(
        prim,
        vec![Some(Arc::new(
            move |parent, dx, val_out, _primals, _params, prov| {
                deriv(parent, dx, Arc::clone(val_out), prov)
            },
        ))],
    );
}

fn reg_zero_jvp(prim: &Primitive, arity: usize) {
    let p_clone = prim.clone();
    let rule: JvpRule = Arc::new(move |parent, primals, _tangents, params, prov| {
        let val_out = lax_bind_with_parent(parent, &p_clone, primals, params, prov)?;
        let z = p2tz_core(&val_out, prov)?;
        Ok((val_out, z))
    });
    assert_eq!(arity, prim.multiple_results() as usize + arity);
    register_jvp(prim, rule);
}

// ---------------------------------------------------------------------------
// Core Primitives Registry (initialized once)
// ---------------------------------------------------------------------------

struct LaxCorePrims {
    // Unary
    neg: Primitive,
    abs: Primitive,
    sign: Primitive,
    conj: Primitive,
    real: Primitive,
    imag: Primitive,
    exp: Primitive,
    expm1: Primitive,
    exp2: Primitive,
    log: Primitive,
    log1p: Primitive,
    sqrt: Primitive,
    rsqrt: Primitive,
    cbrt: Primitive,
    square: Primitive,
    sin: Primitive,
    cos: Primitive,
    tan: Primitive,
    asin: Primitive,
    acos: Primitive,
    atan: Primitive,
    sinh: Primitive,
    cosh: Primitive,
    tanh: Primitive,
    asinh: Primitive,
    acosh: Primitive,
    atanh: Primitive,
    floor: Primitive,
    ceil: Primitive,
    round: Primitive,
    is_finite: Primitive,
    logistic: Primitive,
    erf: Primitive,
    erfc: Primitive,
    bitwise_not: Primitive,
    // Binary
    add: Primitive,
    sub: Primitive,
    mul: Primitive,
    div: Primitive,
    rem: Primitive,
    pow: Primitive,
    integer_pow: Primitive,
    max: Primitive,
    min: Primitive,
    atan2: Primitive,
    complex: Primitive,
    eq: Primitive,
    ne: Primitive,
    lt: Primitive,
    le: Primitive,
    gt: Primitive,
    ge: Primitive,
    bitwise_and: Primitive,
    bitwise_or: Primitive,
    bitwise_xor: Primitive,
    shift_left: Primitive,
    shift_right_arithmetic: Primitive,
    shift_right_logical: Primitive,
    // Ternary / Conversion
    select_n: Primitive,
    clamp: Primitive,
    convert_element_type: Primitive,
    bitcast_convert_type: Primitive,
    // Shape / Layout / Reductions
    reduce_sum: Primitive,
    broadcast_in_dim: Primitive,
    reshape: Primitive,
    transpose: Primitive,
    rev: Primitive,
    squeeze: Primitive,
    concatenate: Primitive,
    iota: Primitive,
    slice: Primitive,
}

static LAX_CORE_PRIMS: LazyLock<LaxCorePrims> = LazyLock::new(|| {
    let ep = empty_params();
    let neg = build_unary_prim(
        "neg",
        UnaryOutDtype::Same,
        |x| -x,
        Some(|z| [-z[0], -z[1]]),
        Some(i64::wrapping_neg),
    );
    let abs = build_unary_prim(
        "abs",
        UnaryOutDtype::RealPartOfComplex,
        f64::abs,
        Some(|z| [z[0].hypot(z[1]), 0.0]),
        Some(i64::wrapping_abs),
    );
    let sign = build_unary_prim(
        "sign",
        UnaryOutDtype::Same,
        |x| {
            if x == 0.0 || x.is_nan() {
                x
            } else {
                x.signum()
            }
        },
        None,
        Some(|x| x.signum()),
    );
    let conj = build_unary_prim(
        "conj",
        UnaryOutDtype::Same,
        |x| x,
        Some(|z| [z[0], -z[1]]),
        Some(|x| x),
    );
    let real = build_unary_prim(
        "real",
        UnaryOutDtype::RealPartOfComplex,
        |x| x,
        Some(|z| [z[0], 0.0]),
        Some(|x| x),
    );
    let imag = build_unary_prim(
        "imag",
        UnaryOutDtype::RealPartOfComplex,
        |_| 0.0,
        Some(|z| [z[1], 0.0]),
        Some(|_| 0),
    );
    let exp = build_unary_prim("exp", UnaryOutDtype::Same, f64::exp, Some(c_exp), None);
    let expm1 = build_unary_prim("expm1", UnaryOutDtype::Same, f64::exp_m1, None, None);
    let exp2 = build_unary_prim("exp2", UnaryOutDtype::Same, f64::exp2, None, None);
    let log = build_unary_prim("log", UnaryOutDtype::Same, f64::ln, Some(c_ln), None);
    let log1p = build_unary_prim("log1p", UnaryOutDtype::Same, f64::ln_1p, None, None);
    let sqrt = build_unary_prim("sqrt", UnaryOutDtype::Same, f64::sqrt, Some(c_sqrt), None);
    let rsqrt = build_unary_prim(
        "rsqrt",
        UnaryOutDtype::Same,
        |x| 1.0 / x.sqrt(),
        Some(|z| c_div([1.0, 0.0], c_sqrt(z))),
        None,
    );
    let cbrt = build_unary_prim("cbrt", UnaryOutDtype::Same, f64::cbrt, None, None);
    let square = build_unary_prim(
        "square",
        UnaryOutDtype::Same,
        |x| x * x,
        Some(|z| c_mul(z, z)),
        Some(|x| x.wrapping_mul(x)),
    );
    let sin = build_unary_prim("sin", UnaryOutDtype::Same, f64::sin, Some(c_sin), None);
    let cos = build_unary_prim("cos", UnaryOutDtype::Same, f64::cos, Some(c_cos), None);
    let tan = build_unary_prim(
        "tan",
        UnaryOutDtype::Same,
        f64::tan,
        Some(|z| c_div(c_sin(z), c_cos(z))),
        None,
    );
    let asin = build_unary_prim("asin", UnaryOutDtype::Same, f64::asin, None, None);
    let acos = build_unary_prim("acos", UnaryOutDtype::Same, f64::acos, None, None);
    let atan = build_unary_prim("atan", UnaryOutDtype::Same, f64::atan, None, None);
    let sinh = build_unary_prim("sinh", UnaryOutDtype::Same, f64::sinh, Some(c_sinh), None);
    let cosh = build_unary_prim("cosh", UnaryOutDtype::Same, f64::cosh, Some(c_cosh), None);
    let tanh = build_unary_prim(
        "tanh",
        UnaryOutDtype::Same,
        f64::tanh,
        Some(|z| c_div(c_sinh(z), c_cosh(z))),
        None,
    );
    let asinh = build_unary_prim("asinh", UnaryOutDtype::Same, f64::asinh, None, None);
    let acosh = build_unary_prim("acosh", UnaryOutDtype::Same, f64::acosh, None, None);
    let atanh = build_unary_prim("atanh", UnaryOutDtype::Same, f64::atanh, None, None);
    let floor = build_unary_prim("floor", UnaryOutDtype::Same, f64::floor, None, None);
    let ceil = build_unary_prim("ceil", UnaryOutDtype::Same, f64::ceil, None, None);
    let round = build_unary_prim(
        "round",
        UnaryOutDtype::Same,
        f64::round_ties_even,
        None,
        None,
    );
    let is_finite = build_unary_prim("is_finite", UnaryOutDtype::AlwaysBool, |_| 0.0, None, None);
    let logistic = build_unary_prim(
        "logistic",
        UnaryOutDtype::Same,
        |x| 1.0 / (1.0 + (-x).exp()),
        Some(|z| c_div([1.0, 0.0], c_add([1.0, 0.0], c_exp([-z[0], -z[1]])))),
        None,
    );
    let erf = build_unary_prim("erf", UnaryOutDtype::Same, erf_f64, None, None);
    let erfc = build_unary_prim("erfc", UnaryOutDtype::Same, erfc_f64, None, None);
    let bitwise_not = build_unary_prim(
        "bitwise_not",
        UnaryOutDtype::Same,
        |x| (!(x as i64)) as f64,
        None,
        Some(|x| !x),
    );
    // Fix bitwise_not for bool cleanly by overriding impl
    bitwise_not.def_impl(Arc::new(|args, _params| {
        let x = core_to_array(&args[0])?;
        let data = if x.dtype() == DType::Bool {
            ArrayData::Bool(x.data().to_bool_vec().into_iter().map(|b| !b).collect())
        } else if x.dtype().kind() == DTypeKind::UnsignedInteger {
            let v: Vec<u64> = x.data().to_u64_vec().into_iter().map(|u| !u).collect();
            ArrayData::from_u64_vec(&v, x.dtype()).map_err(CoreIrError::Source)?
        } else {
            let v: Vec<i64> = x.data().to_i64_vec().into_iter().map(|i| !i).collect();
            ArrayData::from_i64_vec(&v, x.dtype()).map_err(CoreIrError::Source)?
        };
        Array::from_data(x.shape().to_vec(), x.dtype(), x.weak_type(), data)
            .map(array_val)
            .map_err(CoreIrError::Source)
    }));

    // Binary primitives
    let add = build_binary_prim("add", BinaryKind::Add);
    let sub = build_binary_prim("sub", BinaryKind::Sub);
    let mul = build_binary_prim("mul", BinaryKind::Mul);
    let div = build_binary_prim("div", BinaryKind::Div);
    let rem = build_binary_prim("rem", BinaryKind::Rem);
    let pow = build_binary_prim("pow", BinaryKind::Pow);
    let max = build_binary_prim("max", BinaryKind::Max);
    let min = build_binary_prim("min", BinaryKind::Min);
    let atan2 = build_binary_prim("atan2", BinaryKind::Atan2);
    let complex = build_binary_prim("complex", BinaryKind::Complex);
    let eq = build_binary_prim("eq", BinaryKind::Eq);
    let ne = build_binary_prim("ne", BinaryKind::Ne);
    let lt = build_binary_prim("lt", BinaryKind::Lt);
    let le = build_binary_prim("le", BinaryKind::Le);
    let gt = build_binary_prim("gt", BinaryKind::Gt);
    let ge = build_binary_prim("ge", BinaryKind::Ge);
    let bitwise_and = build_binary_prim("and", BinaryKind::BitwiseAnd);
    let bitwise_or = build_binary_prim("or", BinaryKind::BitwiseOr);
    let bitwise_xor = build_binary_prim("xor", BinaryKind::BitwiseXor);
    let shift_left = build_binary_prim("shift_left", BinaryKind::ShiftLeft);
    let shift_right_arithmetic =
        build_binary_prim("shift_right_arithmetic", BinaryKind::ShiftRightArith);
    let shift_right_logical = build_binary_prim("shift_right_logical", BinaryKind::ShiftRightLogic);

    // integer_pow
    let integer_pow = Primitive::new("integer_pow");
    integer_pow.def_impl(Arc::new(|args, params| {
        let x = core_to_array(&args[0])?;
        let y = {
            let g = params.read().expect("params lock poisoned");
            g.get("y")
                .and_then(|v| v.downcast_ref::<i64>().copied())
                .unwrap_or(1)
        };
        let n = x.size();
        let data = if x.dtype().kind() == DTypeKind::ComplexFloating {
            let vals = x.data().to_c128_vec();
            let res: Vec<[f64; 2]> = if y == 0 {
                vec![[1.0, 0.0]; n]
            } else {
                vals.into_iter()
                    .map(|z| c_pow(z, [y as f64, 0.0]))
                    .collect()
            };
            ArrayData::from_c128_vec(&res, x.dtype()).map_err(CoreIrError::Source)?
        } else if matches!(
            x.dtype().kind(),
            DTypeKind::SignedInteger | DTypeKind::UnsignedInteger
        ) {
            let vals = x.data().to_i64_vec();
            let res: Vec<i64> = if y < 0 {
                vec![0; n]
            } else {
                vals.into_iter().map(|v| v.wrapping_pow(y as u32)).collect()
            };
            ArrayData::from_i64_vec(&res, x.dtype()).map_err(CoreIrError::Source)?
        } else {
            let vals = x.data().to_f64_vec();
            let res: Vec<f64> = vals.into_iter().map(|v| v.powi(y as i32)).collect();
            ArrayData::from_f64_vec(&res, x.dtype()).map_err(CoreIrError::Source)?
        };
        Array::from_data(x.shape().to_vec(), x.dtype(), x.weak_type(), data)
            .map(array_val)
            .map_err(CoreIrError::Source)
    }));
    integer_pow.def_abstract_eval(unary_abs_eval(UnaryOutDtype::Same));
    defvectorized(&integer_pow);

    // select_n
    let select_n = Primitive::new("select_n");
    select_n.def_impl(Arc::new(|args, _params| {
        if args.len() < 2 {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::TypeError,
                "select_n requires selector and at least 1 case",
            )));
        }
        let which = core_to_array(&args[0])?;
        let mut cases = Vec::with_capacity(args.len() - 1);
        for a in &args[1..] {
            cases.push(core_to_array(a)?);
        }
        let mut aval_refs: Vec<ShapedArray> = Vec::with_capacity(args.len());
        aval_refs.push(which.aval());
        for c in &cases {
            aval_refs.push(c.aval());
        }
        let ref_slices: Vec<&ShapedArray> = aval_refs.iter().collect();
        let out_shape =
            broadcasting_shape_rule("select_n", &ref_slices).map_err(CoreIrError::Source)?;
        let case_refs: Vec<&ShapedArray> = aval_refs[1..].iter().collect();
        check_same_dtypes("select_n", &case_refs).map_err(CoreIrError::Source)?;
        let out_dtype = cases[0].dtype();
        let weak = cases.iter().all(|c| c.weak_type());
        let bcast = |arr: &Array| -> Result<Array, CoreIrError> {
            if arr.shape() == out_shape.as_slice() {
                Ok(arr.clone())
            } else if arr.ndim() == 0 {
                arr.broadcast_in_dim_host(out_shape.clone(), &[])
                    .map_err(CoreIrError::Source)
            } else {
                let d: Vec<usize> = (0..arr.ndim()).collect();
                arr.broadcast_in_dim_host(out_shape.clone(), &d)
                    .map_err(CoreIrError::Source)
            }
        };
        let bw = bcast(&which)?;
        let mut bcases = Vec::with_capacity(cases.len());
        for c in &cases {
            bcases.push(bcast(c)?);
        }
        let w_indices: Vec<usize> = if bw.dtype() == DType::Bool {
            bw.data()
                .to_bool_vec()
                .into_iter()
                .map(usize::from)
                .collect()
        } else {
            bw.data()
                .to_i64_vec()
                .into_iter()
                .map(|i| i.clamp(0, (bcases.len() - 1) as i64) as usize)
                .collect()
        };
        let n = w_indices.len();
        let data = if out_dtype == DType::Bool {
            let bufs: Vec<Vec<bool>> = bcases.iter().map(|c| c.data().to_bool_vec()).collect();
            ArrayData::Bool(
                (0..n)
                    .map(|i| bufs[w_indices[i].min(bufs.len() - 1)][i])
                    .collect(),
            )
        } else if matches!(
            out_dtype.kind(),
            DTypeKind::SignedInteger | DTypeKind::UnsignedInteger
        ) {
            let bufs: Vec<Vec<i64>> = bcases.iter().map(|c| c.data().to_i64_vec()).collect();
            let vals: Vec<i64> = (0..n)
                .map(|i| bufs[w_indices[i].min(bufs.len() - 1)][i])
                .collect();
            ArrayData::from_i64_vec(&vals, out_dtype).map_err(CoreIrError::Source)?
        } else {
            let bufs: Vec<Vec<[f64; 2]>> = bcases.iter().map(|c| c.data().to_c128_vec()).collect();
            let vals: Vec<[f64; 2]> = (0..n)
                .map(|i| bufs[w_indices[i].min(bufs.len() - 1)][i])
                .collect();
            ArrayData::from_c128_vec(&vals, out_dtype).map_err(CoreIrError::Source)?
        };
        Array::from_data(out_shape, out_dtype, weak, data)
            .map(array_val)
            .map_err(CoreIrError::Source)
    }));
    select_n.def_abstract_eval(Arc::new(|args, _params| {
        let avals = extract_avals(args)?;
        if avals.len() < 2 {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::TypeError,
                "select_n abstract_eval requires selector and >= 1 cases",
            )));
        }
        let refs: Vec<&ShapedArray> = avals.iter().collect();
        let out_shape = broadcasting_shape_rule("select_n", &refs).map_err(CoreIrError::Source)?;
        let case_refs: Vec<&ShapedArray> = avals[1..].iter().collect();
        check_same_dtypes("select_n", &case_refs).map_err(CoreIrError::Source)?;
        let weak = avals[1..].iter().all(|c| c.weak_type());
        Ok(shaped_out(ShapedArray::new(
            out_shape,
            avals[1].dtype(),
            weak,
        )))
    }));
    def_lax_broadcasting(&select_n);

    // clamp(min, x, max)
    let clamp = Primitive::new("clamp");
    clamp.def_impl(Arc::new(|args, _params| {
        if args.len() != 3 {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::TypeError,
                "clamp expects 3 arguments (min, operand, max)",
            )));
        }
        let lo = core_to_array(&args[0])?;
        let x = core_to_array(&args[1])?;
        let hi = core_to_array(&args[2])?;
        let avals = [lo.aval(), x.aval(), hi.aval()];
        let refs: Vec<&ShapedArray> = avals.iter().collect();
        check_same_dtypes("clamp", &refs).map_err(CoreIrError::Source)?;
        let out_shape = broadcasting_shape_rule("clamp", &refs).map_err(CoreIrError::Source)?;
        let weak = lo.weak_type() && x.weak_type() && hi.weak_type();
        let bcast = |arr: Array| -> Result<Array, CoreIrError> {
            if arr.shape() == out_shape.as_slice() {
                Ok(arr)
            } else if arr.ndim() == 0 {
                arr.broadcast_in_dim_host(out_shape.clone(), &[])
                    .map_err(CoreIrError::Source)
            } else {
                let d: Vec<usize> = (0..arr.ndim()).collect();
                arr.broadcast_in_dim_host(out_shape.clone(), &d)
                    .map_err(CoreIrError::Source)
            }
        };
        let blo = bcast(lo)?;
        let bx = bcast(x)?;
        let bhi = bcast(hi)?;
        let dtype = bx.dtype();
        let data = if matches!(
            dtype.kind(),
            DTypeKind::SignedInteger | DTypeKind::UnsignedInteger
        ) {
            let vlo = blo.data().to_i64_vec();
            let vx = bx.data().to_i64_vec();
            let vhi = bhi.data().to_i64_vec();
            let res: Vec<i64> = vlo
                .into_iter()
                .zip(vx)
                .zip(vhi)
                .map(|((l, v), h)| v.max(l).min(h))
                .collect();
            ArrayData::from_i64_vec(&res, dtype).map_err(CoreIrError::Source)?
        } else {
            let vlo = blo.data().to_f64_vec();
            let vx = bx.data().to_f64_vec();
            let vhi = bhi.data().to_f64_vec();
            let res: Vec<f64> = vlo
                .into_iter()
                .zip(vx)
                .zip(vhi)
                .map(|((l, v), h)| v.max(l).min(h))
                .collect();
            ArrayData::from_f64_vec(&res, dtype).map_err(CoreIrError::Source)?
        };
        Array::from_data(out_shape, dtype, weak, data)
            .map(array_val)
            .map_err(CoreIrError::Source)
    }));
    clamp.def_abstract_eval(Arc::new(|args, _params| {
        let avals = extract_avals(args)?;
        let refs: Vec<&ShapedArray> = avals.iter().collect();
        check_same_dtypes("clamp", &refs).map_err(CoreIrError::Source)?;
        let out_shape = broadcasting_shape_rule("clamp", &refs).map_err(CoreIrError::Source)?;
        let weak = avals.iter().all(|a| a.weak_type());
        Ok(shaped_out(ShapedArray::new(
            out_shape,
            avals[1].dtype(),
            weak,
        )))
    }));
    def_lax_broadcasting(&clamp);

    // convert_element_type & bitcast_convert_type
    let convert_element_type = Primitive::new("convert_element_type");
    convert_element_type.def_impl(Arc::new(|args, params| {
        let x = core_to_array(&args[0])?;
        let new_dtype = unbox_dtype_param(params, "new_dtype")?;
        let weak_type = unbox_bool_param(params, "weak_type").unwrap_or(false);
        x.cast(new_dtype, weak_type)
            .map(array_val)
            .map_err(CoreIrError::Source)
    }));
    convert_element_type.def_abstract_eval(Arc::new(|args, params| {
        let avals = extract_avals(args)?;
        let new_dtype = unbox_dtype_param(params, "new_dtype")?;
        let weak_type = unbox_bool_param(params, "weak_type").unwrap_or(false);
        Ok(shaped_out(ShapedArray::new(
            avals[0].shape().to_vec(),
            new_dtype,
            weak_type,
        )))
    }));
    defvectorized(&convert_element_type);

    let bitcast_convert_type = Primitive::new("bitcast_convert_type");
    bitcast_convert_type.def_impl(Arc::new(|args, params| {
        let x = core_to_array(&args[0])?;
        let new_dtype = unbox_dtype_param(params, "new_dtype")?;
        let in_bits = x.dtype().bits().unwrap_or(32) as usize;
        let out_bits = new_dtype.bits().unwrap_or(32) as usize;
        if in_bits == out_bits
            && in_bits == 32
            && x.dtype() == DType::Float32
            && new_dtype == DType::Int32
        {
            let ints: Vec<i32> = x
                .data()
                .to_f64_vec()
                .into_iter()
                .map(|v| (v as f32).to_bits() as i32)
                .collect();
            return Array::from_vec_i32(x.shape().to_vec(), ints)
                .map(array_val)
                .map_err(CoreIrError::Source);
        }
        if in_bits == out_bits
            && in_bits == 32
            && x.dtype() == DType::Int32
            && new_dtype == DType::Float32
        {
            let floats: Vec<f32> = x
                .data()
                .to_i64_vec()
                .into_iter()
                .map(|v| f32::from_bits((v as i32) as u32))
                .collect();
            return Array::from_vec_f32(x.shape().to_vec(), floats)
                .map(array_val)
                .map_err(CoreIrError::Source);
        }
        if in_bits == out_bits
            && in_bits == 64
            && x.dtype() == DType::Float64
            && new_dtype == DType::Int64
        {
            let ints: Vec<i64> = x
                .data()
                .to_f64_vec()
                .into_iter()
                .map(|v| v.to_bits() as i64)
                .collect();
            return Array::from_vec_i64(x.shape().to_vec(), ints)
                .map(array_val)
                .map_err(CoreIrError::Source);
        }
        if in_bits == out_bits
            && in_bits == 64
            && x.dtype() == DType::Int64
            && new_dtype == DType::Float64
        {
            let floats: Vec<f64> = x
                .data()
                .to_i64_vec()
                .into_iter()
                .map(|v| f64::from_bits(v as u64))
                .collect();
            return Array::from_vec_f64(x.shape().to_vec(), floats)
                .map(array_val)
                .map_err(CoreIrError::Source);
        }
        x.cast(new_dtype, false)
            .map(array_val)
            .map_err(CoreIrError::Source)
    }));
    bitcast_convert_type.def_abstract_eval(Arc::new(|args, params| {
        let avals = extract_avals(args)?;
        let new_dtype = unbox_dtype_param(params, "new_dtype")?;
        Ok(shaped_out(ShapedArray::new(
            avals[0].shape().to_vec(),
            new_dtype,
            false,
        )))
    }));
    defvectorized(&bitcast_convert_type);

    // reduce_sum
    let reduce_sum = Primitive::new("reduce_sum");
    reduce_sum.def_impl(Arc::new(|args, params| {
        let x = core_to_array(&args[0])?;
        let axes = unbox_usize_vec_param(params, "axes")?;
        x.sum_axis_host(&axes)
            .map(array_val)
            .map_err(CoreIrError::Source)
    }));
    reduce_sum.def_abstract_eval(Arc::new(|args, params| {
        let avals = extract_avals(args)?;
        let axes = unbox_usize_vec_param(params, "axes")?;
        let mut drop = vec![false; avals[0].ndim()];
        for &ax in &axes {
            if ax >= avals[0].ndim() {
                return Err(CoreIrError::Source(SourceError::new(
                    SourceErrorClass::ValueError,
                    format!(
                        "reduce_sum axis {ax} out of bounds for rank {}",
                        avals[0].ndim()
                    ),
                )));
            }
            drop[ax] = true;
        }
        let out_shape: Vec<usize> = avals[0]
            .shape()
            .iter()
            .enumerate()
            .filter_map(|(i, &d)| (!drop[i]).then_some(d))
            .collect();
        Ok(shaped_out(ShapedArray::new(
            out_shape,
            avals[0].dtype(),
            avals[0].weak_type(),
        )))
    }));

    // broadcast_in_dim
    let broadcast_in_dim = Primitive::new("broadcast_in_dim");
    broadcast_in_dim.def_impl(Arc::new(|args, params| {
        let x = core_to_array(&args[0])?;
        let shape = unbox_usize_vec_param(params, "shape")?;
        let bdims = unbox_usize_vec_param(params, "broadcast_dimensions")?;
        x.broadcast_in_dim_host(shape, &bdims)
            .map(array_val)
            .map_err(CoreIrError::Source)
    }));
    broadcast_in_dim.def_abstract_eval(Arc::new(|args, params| {
        let avals = extract_avals(args)?;
        let shape = unbox_usize_vec_param(params, "shape")?;
        let bdims = unbox_usize_vec_param(params, "broadcast_dimensions")?;
        if bdims.len() != avals[0].ndim() {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::TypeError,
                "broadcast_dimensions length mismatch",
            )));
        }
        Ok(shaped_out(ShapedArray::new(
            shape,
            avals[0].dtype(),
            avals[0].weak_type(),
        )))
    }));

    // reshape
    let reshape = Primitive::new("reshape");
    reshape.def_impl(Arc::new(|args, params| {
        let x = core_to_array(&args[0])?;
        let new_sizes = unbox_usize_vec_param(params, "new_sizes")?;
        let dims = {
            let g = params.read().expect("params lock poisoned");
            g.get("dimensions")
                .and_then(|v| v.downcast_ref::<Option<Vec<usize>>>().cloned())
                .flatten()
        };
        let ordered = if let Some(perm) = dims {
            x.transpose_host(&perm).map_err(CoreIrError::Source)?
        } else {
            x
        };
        ordered
            .reshape_host(new_sizes)
            .map(array_val)
            .map_err(CoreIrError::Source)
    }));
    reshape.def_abstract_eval(Arc::new(|args, params| {
        let avals = extract_avals(args)?;
        let new_sizes = unbox_usize_vec_param(params, "new_sizes")?;
        let expected: usize = new_sizes.iter().product();
        if expected != avals[0].size() {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::TypeError,
                format!(
                    "cannot reshape {} elements into {:?}",
                    avals[0].size(),
                    new_sizes
                ),
            )));
        }
        Ok(shaped_out(ShapedArray::new(
            new_sizes,
            avals[0].dtype(),
            avals[0].weak_type(),
        )))
    }));

    // transpose
    let transpose = Primitive::new("transpose");
    transpose.def_impl(Arc::new(|args, params| {
        let x = core_to_array(&args[0])?;
        let perm = unbox_usize_vec_param(params, "permutation")?;
        x.transpose_host(&perm)
            .map(array_val)
            .map_err(CoreIrError::Source)
    }));
    transpose.def_abstract_eval(Arc::new(|args, params| {
        let avals = extract_avals(args)?;
        let perm = unbox_usize_vec_param(params, "permutation")?;
        if perm.len() != avals[0].ndim() {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                "transpose permutation length mismatch",
            )));
        }
        let out_shape: Vec<usize> = perm.iter().map(|&ax| avals[0].shape()[ax]).collect();
        Ok(shaped_out(ShapedArray::new(
            out_shape,
            avals[0].dtype(),
            avals[0].weak_type(),
        )))
    }));

    // rev
    let rev = Primitive::new("rev");
    rev.def_impl(Arc::new(|args, params| {
        let x = core_to_array(&args[0])?;
        let dims = unbox_usize_vec_param(params, "dimensions")?;
        x.rev_host(&dims)
            .map(array_val)
            .map_err(CoreIrError::Source)
    }));
    rev.def_abstract_eval(unary_abs_eval(UnaryOutDtype::Same));

    // squeeze
    let squeeze = Primitive::new("squeeze");
    squeeze.def_impl(Arc::new(|args, params| {
        let x = core_to_array(&args[0])?;
        let dims = unbox_usize_vec_param(params, "dimensions")?;
        x.squeeze_host(&dims)
            .map(array_val)
            .map_err(CoreIrError::Source)
    }));
    squeeze.def_abstract_eval(Arc::new(|args, params| {
        let avals = extract_avals(args)?;
        let dims = unbox_usize_vec_param(params, "dimensions")?;
        let mut drop = vec![false; avals[0].ndim()];
        for &d in &dims {
            if d >= avals[0].ndim() || avals[0].shape()[d] != 1 {
                return Err(CoreIrError::Source(SourceError::new(
                    SourceErrorClass::ValueError,
                    format!("cannot squeeze dim {d} of shape {:?}", avals[0].shape()),
                )));
            }
            drop[d] = true;
        }
        let out_shape: Vec<usize> = avals[0]
            .shape()
            .iter()
            .enumerate()
            .filter_map(|(i, &sz)| (!drop[i]).then_some(sz))
            .collect();
        Ok(shaped_out(ShapedArray::new(
            out_shape,
            avals[0].dtype(),
            avals[0].weak_type(),
        )))
    }));

    // concatenate
    let concatenate = Primitive::new("concatenate");
    concatenate.def_impl(Arc::new(|args, params| {
        let dim = unbox_usize_param(params, "dimension")?;
        let mut owned = Vec::with_capacity(args.len());
        for a in args {
            owned.push(core_to_array(a)?);
        }
        let refs: Vec<&Array> = owned.iter().collect();
        Array::concatenate_host(&refs, dim)
            .map(array_val)
            .map_err(CoreIrError::Source)
    }));
    concatenate.def_abstract_eval(Arc::new(|args, params| {
        let avals = extract_avals(args)?;
        let dim = unbox_usize_param(params, "dimension")?;
        if avals.is_empty() {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                "concatenate requires >= 1 operand",
            )));
        }
        let first = &avals[0];
        let mut out_shape = first.shape().to_vec();
        out_shape[dim] = 0;
        let weak = avals.iter().all(|a| a.weak_type());
        for a in &avals {
            if a.dtype() != first.dtype() || a.ndim() != first.ndim() {
                return Err(CoreIrError::Source(SourceError::new(
                    SourceErrorClass::TypeError,
                    "concatenate operands must match dtype and rank",
                )));
            }
            out_shape[dim] += a.shape()[dim];
        }
        Ok(shaped_out(ShapedArray::new(out_shape, first.dtype(), weak)))
    }));

    // iota
    let iota = Primitive::new("iota");
    iota.def_impl(Arc::new(|_args, params| {
        let dtype = unbox_dtype_param(params, "dtype")?;
        let shape = unbox_usize_vec_param(params, "shape")?;
        let dim = unbox_usize_param(params, "dimension")?;
        let len: usize = shape.iter().product();
        let strides = super::super::array::row_major_strides(&shape);
        let _ = strides;
        let data = if matches!(dtype.kind(), DTypeKind::UnsignedInteger) {
            let mut vals = Vec::with_capacity(len);
            for flat in 0..len {
                let coords = super::super::array::flat_to_coords(flat, &shape);
                vals.push(coords[dim] as u64);
            }
            ArrayData::from_u64_vec(&vals, dtype).map_err(CoreIrError::Source)?
        } else {
            let mut vals = Vec::with_capacity(len);
            for flat in 0..len {
                let coords = super::super::array::flat_to_coords(flat, &shape);
                vals.push(coords[dim] as f64);
            }
            ArrayData::from_f64_vec(&vals, dtype).map_err(CoreIrError::Source)?
        };
        Array::from_data(shape, dtype, false, data)
            .map(array_val)
            .map_err(CoreIrError::Source)
    }));
    iota.def_abstract_eval(Arc::new(|_args, params| {
        let dtype = unbox_dtype_param(params, "dtype")?;
        let shape = unbox_usize_vec_param(params, "shape")?;
        Ok(shaped_out(ShapedArray::new(shape, dtype, false)))
    }));

    // Internal slice_p backing concatenate transpose (public slice lives in lax::slicing)
    let slice_internal = Primitive::new("slice");
    slice_internal.def_impl(Arc::new(|args, params| {
        let x = core_to_array(&args[0])?;
        let starts = unbox_usize_vec_param(params, "start_indices")?;
        let limits = unbox_usize_vec_param(params, "limit_indices")?;
        let strides = unbox_usize_vec_param(params, "strides")?;
        x.slice_host(&starts, &limits, &strides)
            .map(array_val)
            .map_err(CoreIrError::Source)
    }));
    slice_internal.def_abstract_eval(Arc::new(|args, params| {
        let avals = extract_avals(args)?;
        let starts = unbox_usize_vec_param(params, "start_indices")?;
        let limits = unbox_usize_vec_param(params, "limit_indices")?;
        let strides = unbox_usize_vec_param(params, "strides")?;
        let mut out_shape = Vec::with_capacity(avals[0].ndim());
        for i in 0..avals[0].ndim() {
            out_shape.push((limits[i] - starts[i]).div_ceil(strides[i]));
        }
        Ok(shaped_out(ShapedArray::new(
            out_shape,
            avals[0].dtype(),
            avals[0].weak_type(),
        )))
    }));

    // -----------------------------------------------------------------------
    // AD Rules
    // -----------------------------------------------------------------------
    let _ = &ep;

    // Linear unary ops: neg, conj, real, imag
    let neg_c = neg.clone();
    deflinear2(
        &neg,
        Arc::new(move |ct, _args, _params, prov| {
            let p =
                super::super::interpreters::ad::detect_innermost_trace(std::slice::from_ref(&ct));
            Ok(vec![Some(lax_bind_with_parent(
                p.as_ref(),
                &neg_c,
                &[ct],
                &empty_params(),
                prov,
            )?)])
        }),
    );
    let conj_c = conj.clone();
    deflinear2(
        &conj,
        Arc::new(move |ct, _args, _params, prov| {
            let p =
                super::super::interpreters::ad::detect_innermost_trace(std::slice::from_ref(&ct));
            Ok(vec![Some(lax_bind_with_parent(
                p.as_ref(),
                &conj_c,
                &[ct],
                &empty_params(),
                prov,
            )?)])
        }),
    );
    let real_c = real.clone();
    let imag_c = imag.clone();
    let complex_c = complex.clone();
    deflinear2(
        &real,
        Arc::new(move |ct, args, _params, prov| {
            let x_aval = ad_aval_shaped(&args[0], prov)?;
            let r = if x_aval.dtype().kind() == DTypeKind::ComplexFloating {
                let z = zeros_like_val(&ct, prov)?;
                let p = super::super::interpreters::ad::detect_innermost_trace(&[
                    Arc::clone(&ct),
                    Arc::clone(&z),
                ]);
                lax_bind_with_parent(p.as_ref(), &complex_c, &[ct, z], &empty_params(), prov)?
            } else {
                ct
            };
            Ok(vec![Some(r)])
        }),
    );
    let complex_c2 = complex.clone();
    let neg_for_imag = neg.clone();
    deflinear2(
        &imag,
        Arc::new(move |ct, args, _params, prov| {
            let x_aval = ad_aval_shaped(&args[0], prov)?;
            let r = if x_aval.dtype().kind() == DTypeKind::ComplexFloating {
                let z = zeros_like_val(&ct, prov)?;
                let p = super::super::interpreters::ad::detect_innermost_trace(&[
                    Arc::clone(&ct),
                    Arc::clone(&z),
                ]);
                lax_bind_with_parent(p.as_ref(), &complex_c2, &[z, ct], &empty_params(), prov)?
            } else {
                let _ = &neg_for_imag;
                zeros_like_val(&args[0], prov)?
            };
            Ok(vec![Some(r)])
        }),
    );
    let _ = (&real_c, &imag_c);

    // Non-linear unary JVPs
    let mul_c = mul.clone();
    let add_c = add.clone();
    let sub_c = sub.clone();
    let div_c = div.clone();
    let neg_c2 = neg.clone();
    let exp_c = exp.clone();
    let cos_c = cos.clone();
    let sin_c = sin.clone();
    let cosh_c = cosh.clone();
    let sinh_c = sinh.clone();
    let sq_c = square.clone();
    let rsqrt_c = rsqrt.clone();
    let sign_c = sign.clone();
    let real_c2 = real.clone();
    let conj_c2 = conj.clone();

    // abs
    {
        let mul_r = mul_c.clone();
        let div_r = div_c.clone();
        let real_r = real_c2.clone();
        let conj_r = conj_c2.clone();
        let sign_r = sign_c.clone();
        defjvp2(
            &abs,
            vec![Some(Arc::new(
                move |parent, dx, val_out, primals, _params, prov| {
                    let x = &primals[0];
                    let x_aval = ad_aval_shaped(x, prov)?;
                    if x_aval.dtype().kind() == DTypeKind::ComplexFloating {
                        let cx = lax_bind_with_parent(
                            parent,
                            &conj_r,
                            &[Arc::clone(x)],
                            &empty_params(),
                            prov,
                        )?;
                        let prod =
                            lax_bind_with_parent(parent, &mul_r, &[cx, dx], &empty_params(), prov)?;
                        let re =
                            lax_bind_with_parent(parent, &real_r, &[prod], &empty_params(), prov)?;
                        lax_bind_with_parent(
                            parent,
                            &div_r,
                            &[re, Arc::clone(val_out)],
                            &empty_params(),
                            prov,
                        )
                    } else {
                        let s = lax_bind_with_parent(
                            parent,
                            &sign_r,
                            &[Arc::clone(x)],
                            &empty_params(),
                            prov,
                        )?;
                        lax_bind_with_parent(parent, &mul_r, &[s, dx], &empty_params(), prov)
                    }
                },
            ))],
        );
    }
    // exp: exp(x) * dx
    {
        let mul_r = mul_c.clone();
        reg_unary_jvp2(&exp, move |parent, dx, val_out, prov| {
            lax_bind_with_parent(parent, &mul_r, &[val_out, dx], &empty_params(), prov)
        });
    }
    // expm1: exp(x) * dx
    {
        let exp_r = exp_c.clone();
        let mul_r = mul_c.clone();
        reg_unary_jvp(&expm1, move |parent, dx, x, prov| {
            let ex = lax_bind_with_parent(parent, &exp_r, &[x], &empty_params(), prov)?;
            lax_bind_with_parent(parent, &mul_r, &[ex, dx], &empty_params(), prov)
        });
    }
    // exp2: ln(2) * val_out * dx
    {
        let mul_r = mul_c.clone();
        reg_unary_jvp2(&exp2, move |parent, dx, val_out, prov| {
            let ln2 = scalar_const_like(&val_out, std::f64::consts::LN_2, prov)?;
            let scaled =
                lax_bind_with_parent(parent, &mul_r, &[ln2, val_out], &empty_params(), prov)?;
            lax_bind_with_parent(parent, &mul_r, &[scaled, dx], &empty_params(), prov)
        });
    }
    // log: dx / x
    {
        let div_r = div_c.clone();
        reg_unary_jvp(&log, move |parent, dx, x, prov| {
            lax_bind_with_parent(parent, &div_r, &[dx, x], &empty_params(), prov)
        });
    }
    // log1p: dx / (1 + x)
    {
        let add_r = add_c.clone();
        let div_r = div_c.clone();
        reg_unary_jvp(&log1p, move |parent, dx, x, prov| {
            let one = scalar_const_like(&x, 1.0, prov)?;
            let xp1 = lax_bind_with_parent(parent, &add_r, &[one, x], &empty_params(), prov)?;
            lax_bind_with_parent(parent, &div_r, &[dx, xp1], &empty_params(), prov)
        });
    }
    // sqrt: dx / (2 * val_out)
    {
        let mul_r = mul_c.clone();
        let div_r = div_c.clone();
        reg_unary_jvp2(&sqrt, move |parent, dx, val_out, prov| {
            let two = scalar_const_like(&val_out, 2.0, prov)?;
            let denom =
                lax_bind_with_parent(parent, &mul_r, &[two, val_out], &empty_params(), prov)?;
            lax_bind_with_parent(parent, &div_r, &[dx, denom], &empty_params(), prov)
        });
    }
    // rsqrt: -0.5 * val_out * dx / x
    {
        let mul_r = mul_c.clone();
        let div_r = div_c.clone();
        defjvp2(
            &rsqrt,
            vec![Some(Arc::new(
                move |parent, dx, val_out, primals, _params, prov| {
                    let half = scalar_const_like(val_out, -0.5, prov)?;
                    let a = lax_bind_with_parent(
                        parent,
                        &mul_r,
                        &[half, Arc::clone(val_out)],
                        &empty_params(),
                        prov,
                    )?;
                    let b = lax_bind_with_parent(parent, &mul_r, &[a, dx], &empty_params(), prov)?;
                    lax_bind_with_parent(
                        parent,
                        &div_r,
                        &[b, Arc::clone(&primals[0])],
                        &empty_params(),
                        prov,
                    )
                },
            ))],
        );
    }
    // cbrt: dx / (3 * val_out^2)
    {
        let mul_r = mul_c.clone();
        let div_r = div_c.clone();
        let sq_r = sq_c.clone();
        reg_unary_jvp2(&cbrt, move |parent, dx, val_out, prov| {
            let three = scalar_const_like(&val_out, 3.0, prov)?;
            let s = lax_bind_with_parent(parent, &sq_r, &[val_out], &empty_params(), prov)?;
            let denom = lax_bind_with_parent(parent, &mul_r, &[three, s], &empty_params(), prov)?;
            lax_bind_with_parent(parent, &div_r, &[dx, denom], &empty_params(), prov)
        });
    }
    // square: 2 * x * dx
    {
        let mul_r = mul_c.clone();
        reg_unary_jvp(&square, move |parent, dx, x, prov| {
            let two = scalar_const_like(&x, 2.0, prov)?;
            let tx = lax_bind_with_parent(parent, &mul_r, &[two, x], &empty_params(), prov)?;
            lax_bind_with_parent(parent, &mul_r, &[tx, dx], &empty_params(), prov)
        });
    }
    // sin, cos, tan, sinh, cosh, tanh
    {
        let cos_r = cos_c.clone();
        let mul_r = mul_c.clone();
        reg_unary_jvp(&sin, move |parent, dx, x, prov| {
            let c = lax_bind_with_parent(parent, &cos_r, &[x], &empty_params(), prov)?;
            lax_bind_with_parent(parent, &mul_r, &[c, dx], &empty_params(), prov)
        });
    }
    {
        let sin_r = sin_c.clone();
        let neg_r = neg_c2.clone();
        let mul_r = mul_c.clone();
        reg_unary_jvp(&cos, move |parent, dx, x, prov| {
            let s = lax_bind_with_parent(parent, &sin_r, &[x], &empty_params(), prov)?;
            let ns = lax_bind_with_parent(parent, &neg_r, &[s], &empty_params(), prov)?;
            lax_bind_with_parent(parent, &mul_r, &[ns, dx], &empty_params(), prov)
        });
    }
    {
        let cos_r = cos_c.clone();
        let sq_r = sq_c.clone();
        let div_r = div_c.clone();
        reg_unary_jvp(&tan, move |parent, dx, x, prov| {
            let c = lax_bind_with_parent(parent, &cos_r, &[x], &empty_params(), prov)?;
            let c2 = lax_bind_with_parent(parent, &sq_r, &[c], &empty_params(), prov)?;
            lax_bind_with_parent(parent, &div_r, &[dx, c2], &empty_params(), prov)
        });
    }
    {
        let cosh_r = cosh_c.clone();
        let mul_r = mul_c.clone();
        reg_unary_jvp(&sinh, move |parent, dx, x, prov| {
            let c = lax_bind_with_parent(parent, &cosh_r, &[x], &empty_params(), prov)?;
            lax_bind_with_parent(parent, &mul_r, &[c, dx], &empty_params(), prov)
        });
    }
    {
        let sinh_r = sinh_c.clone();
        let mul_r = mul_c.clone();
        reg_unary_jvp(&cosh, move |parent, dx, x, prov| {
            let s = lax_bind_with_parent(parent, &sinh_r, &[x], &empty_params(), prov)?;
            lax_bind_with_parent(parent, &mul_r, &[s, dx], &empty_params(), prov)
        });
    }
    {
        let sq_r = sq_c.clone();
        let sub_r = sub_c.clone();
        let mul_r = mul_c.clone();
        reg_unary_jvp2(&tanh, move |parent, dx, val_out, prov| {
            let one = scalar_const_like(&val_out, 1.0, prov)?;
            let y2 = lax_bind_with_parent(parent, &sq_r, &[val_out], &empty_params(), prov)?;
            let deriv = lax_bind_with_parent(parent, &sub_r, &[one, y2], &empty_params(), prov)?;
            lax_bind_with_parent(parent, &mul_r, &[deriv, dx], &empty_params(), prov)
        });
    }
    // asin, acos, atan, asinh, acosh, atanh
    {
        let sq_r = sq_c.clone();
        let sub_r = sub_c.clone();
        let rsqrt_r = rsqrt_c.clone();
        let mul_r = mul_c.clone();
        reg_unary_jvp(&asin, move |parent, dx, x, prov| {
            let one = scalar_const_like(&x, 1.0, prov)?;
            let x2 = lax_bind_with_parent(parent, &sq_r, &[x], &empty_params(), prov)?;
            let omx2 = lax_bind_with_parent(parent, &sub_r, &[one, x2], &empty_params(), prov)?;
            let d = lax_bind_with_parent(parent, &rsqrt_r, &[omx2], &empty_params(), prov)?;
            lax_bind_with_parent(parent, &mul_r, &[d, dx], &empty_params(), prov)
        });
    }
    {
        let sq_r = sq_c.clone();
        let sub_r = sub_c.clone();
        let rsqrt_r = rsqrt_c.clone();
        let neg_r = neg_c2.clone();
        let mul_r = mul_c.clone();
        reg_unary_jvp(&acos, move |parent, dx, x, prov| {
            let one = scalar_const_like(&x, 1.0, prov)?;
            let x2 = lax_bind_with_parent(parent, &sq_r, &[x], &empty_params(), prov)?;
            let omx2 = lax_bind_with_parent(parent, &sub_r, &[one, x2], &empty_params(), prov)?;
            let d = lax_bind_with_parent(parent, &rsqrt_r, &[omx2], &empty_params(), prov)?;
            let nd = lax_bind_with_parent(parent, &neg_r, &[d], &empty_params(), prov)?;
            lax_bind_with_parent(parent, &mul_r, &[nd, dx], &empty_params(), prov)
        });
    }
    {
        let sq_r = sq_c.clone();
        let add_r = add_c.clone();
        let div_r = div_c.clone();
        reg_unary_jvp(&atan, move |parent, dx, x, prov| {
            let one = scalar_const_like(&x, 1.0, prov)?;
            let x2 = lax_bind_with_parent(parent, &sq_r, &[x], &empty_params(), prov)?;
            let opx2 = lax_bind_with_parent(parent, &add_r, &[one, x2], &empty_params(), prov)?;
            lax_bind_with_parent(parent, &div_r, &[dx, opx2], &empty_params(), prov)
        });
    }
    {
        let sq_r = sq_c.clone();
        let add_r = add_c.clone();
        let rsqrt_r = rsqrt_c.clone();
        let mul_r = mul_c.clone();
        reg_unary_jvp(&asinh, move |parent, dx, x, prov| {
            let one = scalar_const_like(&x, 1.0, prov)?;
            let x2 = lax_bind_with_parent(parent, &sq_r, &[x], &empty_params(), prov)?;
            let opx2 = lax_bind_with_parent(parent, &add_r, &[x2, one], &empty_params(), prov)?;
            let d = lax_bind_with_parent(parent, &rsqrt_r, &[opx2], &empty_params(), prov)?;
            lax_bind_with_parent(parent, &mul_r, &[d, dx], &empty_params(), prov)
        });
    }
    {
        let sq_r = sq_c.clone();
        let sub_r = sub_c.clone();
        let rsqrt_r = rsqrt_c.clone();
        let mul_r = mul_c.clone();
        reg_unary_jvp(&acosh, move |parent, dx, x, prov| {
            let one = scalar_const_like(&x, 1.0, prov)?;
            let x2 = lax_bind_with_parent(parent, &sq_r, &[x], &empty_params(), prov)?;
            let x2m1 = lax_bind_with_parent(parent, &sub_r, &[x2, one], &empty_params(), prov)?;
            let d = lax_bind_with_parent(parent, &rsqrt_r, &[x2m1], &empty_params(), prov)?;
            lax_bind_with_parent(parent, &mul_r, &[d, dx], &empty_params(), prov)
        });
    }
    {
        let sq_r = sq_c.clone();
        let sub_r = sub_c.clone();
        let div_r = div_c.clone();
        reg_unary_jvp(&atanh, move |parent, dx, x, prov| {
            let one = scalar_const_like(&x, 1.0, prov)?;
            let x2 = lax_bind_with_parent(parent, &sq_r, &[x], &empty_params(), prov)?;
            let omx2 = lax_bind_with_parent(parent, &sub_r, &[one, x2], &empty_params(), prov)?;
            lax_bind_with_parent(parent, &div_r, &[dx, omx2], &empty_params(), prov)
        });
    }
    // logistic: val * (1 - val) * dx
    {
        let sub_r = sub_c.clone();
        let mul_r = mul_c.clone();
        reg_unary_jvp2(&logistic, move |parent, dx, val_out, prov| {
            let one = scalar_const_like(&val_out, 1.0, prov)?;
            let omv = lax_bind_with_parent(
                parent,
                &sub_r,
                &[one, Arc::clone(&val_out)],
                &empty_params(),
                prov,
            )?;
            let d = lax_bind_with_parent(parent, &mul_r, &[val_out, omv], &empty_params(), prov)?;
            lax_bind_with_parent(parent, &mul_r, &[d, dx], &empty_params(), prov)
        });
    }
    // erf: (2/sqrt(pi)) * exp(-x^2) * dx; erfc: -erf'(x)
    {
        let sq_r = sq_c.clone();
        let neg_r = neg_c2.clone();
        let exp_r = exp_c.clone();
        let mul_r = mul_c.clone();
        let c_erf = 2.0 / std::f64::consts::PI.sqrt();
        reg_unary_jvp(&erf, move |parent, dx, x, prov| {
            let k = scalar_const_like(&x, c_erf, prov)?;
            let x2 = lax_bind_with_parent(parent, &sq_r, &[x], &empty_params(), prov)?;
            let nx2 = lax_bind_with_parent(parent, &neg_r, &[x2], &empty_params(), prov)?;
            let e = lax_bind_with_parent(parent, &exp_r, &[nx2], &empty_params(), prov)?;
            let ke = lax_bind_with_parent(parent, &mul_r, &[k, e], &empty_params(), prov)?;
            lax_bind_with_parent(parent, &mul_r, &[ke, dx], &empty_params(), prov)
        });
    }
    {
        let sq_r = sq_c.clone();
        let neg_r = neg_c2.clone();
        let exp_r = exp_c.clone();
        let mul_r = mul_c.clone();
        let c_erfc = -2.0 / std::f64::consts::PI.sqrt();
        reg_unary_jvp(&erfc, move |parent, dx, x, prov| {
            let k = scalar_const_like(&x, c_erfc, prov)?;
            let x2 = lax_bind_with_parent(parent, &sq_r, &[x], &empty_params(), prov)?;
            let nx2 = lax_bind_with_parent(parent, &neg_r, &[x2], &empty_params(), prov)?;
            let e = lax_bind_with_parent(parent, &exp_r, &[nx2], &empty_params(), prov)?;
            let ke = lax_bind_with_parent(parent, &mul_r, &[k, e], &empty_params(), prov)?;
            lax_bind_with_parent(parent, &mul_r, &[ke, dx], &empty_params(), prov)
        });
    }

    // Zero-tangent non-differentiable ops
    for p_zero in [
        &sign,
        &floor,
        &ceil,
        &round,
        &is_finite,
        &bitwise_not,
        &eq,
        &ne,
        &lt,
        &le,
        &gt,
        &ge,
        &bitwise_and,
        &bitwise_or,
        &bitwise_xor,
        &shift_left,
        &shift_right_arithmetic,
        &shift_right_logical,
        &iota,
        &bitcast_convert_type,
    ] {
        reg_zero_jvp(p_zero, 1);
    }

    // Binary AD: add, sub (deflinear2 with unbroadcast_ct!)
    deflinear2(
        &add,
        Arc::new(|ct, args, _params, prov| {
            let p = super::super::interpreters::ad::detect_innermost_trace(&[Arc::clone(&ct)]);
            let a_av = ad_aval_shaped(&args[0], prov)?;
            let b_av = ad_aval_shaped(&args[1], prov)?;
            let ca = if is_undefined_primal(&args[0]) {
                Some(unbroadcast_ct(
                    p.as_ref(),
                    Arc::clone(&ct),
                    a_av.shape(),
                    prov,
                )?)
            } else {
                None
            };
            let cb = if is_undefined_primal(&args[1]) {
                Some(unbroadcast_ct(p.as_ref(), ct, b_av.shape(), prov)?)
            } else {
                None
            };
            Ok(vec![ca, cb])
        }),
    );
    {
        let neg_r = neg_c2.clone();
        deflinear2(
            &sub,
            Arc::new(move |ct, args, _params, prov| {
                let p = super::super::interpreters::ad::detect_innermost_trace(&[Arc::clone(&ct)]);
                let a_av = ad_aval_shaped(&args[0], prov)?;
                let b_av = ad_aval_shaped(&args[1], prov)?;
                let ca = if is_undefined_primal(&args[0]) {
                    Some(unbroadcast_ct(
                        p.as_ref(),
                        Arc::clone(&ct),
                        a_av.shape(),
                        prov,
                    )?)
                } else {
                    None
                };
                let cb = if is_undefined_primal(&args[1]) {
                    let nct =
                        lax_bind_with_parent(p.as_ref(), &neg_r, &[ct], &empty_params(), prov)?;
                    Some(unbroadcast_ct(p.as_ref(), nct, b_av.shape(), prov)?)
                } else {
                    None
                };
                Ok(vec![ca, cb])
            }),
        );
    }
    // mul: defbilinear with unbroadcast_ct
    {
        let mul_l = mul_c.clone();
        let mul_r = mul_c.clone();
        defbilinear(
            &mul,
            Arc::new(move |ct, x, y, _params, prov| {
                let p = super::super::interpreters::ad::detect_innermost_trace(&[
                    Arc::clone(&ct),
                    Arc::clone(y),
                ]);
                let x_av = ad_aval_shaped(x, prov)?;
                let prod = lax_bind_with_parent(
                    p.as_ref(),
                    &mul_l,
                    &[ct, Arc::clone(y)],
                    &empty_params(),
                    prov,
                )?;
                unbroadcast_ct(p.as_ref(), prod, x_av.shape(), prov)
            }),
            Arc::new(move |ct, x, y, _params, prov| {
                let p = super::super::interpreters::ad::detect_innermost_trace(&[
                    Arc::clone(x),
                    Arc::clone(&ct),
                ]);
                let y_av = ad_aval_shaped(y, prov)?;
                let prod = lax_bind_with_parent(
                    p.as_ref(),
                    &mul_r,
                    &[Arc::clone(x), ct],
                    &empty_params(),
                    prov,
                )?;
                unbroadcast_ct(p.as_ref(), prod, y_av.shape(), prov)
            }),
        );
    }
    // div: JVP + numerator transpose
    {
        let div_l = div_c.clone();
        let div_l2 = div_c.clone();
        let mul_r = mul_c.clone();
        let sub_r = sub_c.clone();
        let sq_r = sq_c.clone();
        let div_tr = div_c.clone();
        defjvp(
            &div,
            vec![
                Some(Arc::new(move |parent, dx, primals, _params, prov| {
                    lax_bind_with_parent(
                        parent,
                        &div_l,
                        &[dx, Arc::clone(&primals[1])],
                        &empty_params(),
                        prov,
                    )
                })),
                Some(Arc::new(move |parent, dy, primals, _params, prov| {
                    // -(x * dy) / y^2
                    let num = lax_bind_with_parent(
                        parent,
                        &mul_r,
                        &[Arc::clone(&primals[0]), dy],
                        &empty_params(),
                        prov,
                    )?;
                    let y2 = lax_bind_with_parent(
                        parent,
                        &sq_r,
                        &[Arc::clone(&primals[1])],
                        &empty_params(),
                        prov,
                    )?;
                    let q =
                        lax_bind_with_parent(parent, &div_l2, &[num, y2], &empty_params(), prov)?;
                    let z = zeros_like_val(&q, prov)?;
                    lax_bind_with_parent(parent, &sub_r, &[z, q], &empty_params(), prov)
                })),
            ],
        );
        register_transpose(
            &div,
            Arc::new(move |ct, args, _params, prov| {
                if !is_undefined_primal(&args[0]) || is_undefined_primal(&args[1]) {
                    return Err(CoreIrError::Source(SourceError::new(
                        SourceErrorClass::TypeError,
                        "div transpose only defined for linear numerator",
                    )));
                }
                let p = super::super::interpreters::ad::detect_innermost_trace(&[
                    Arc::clone(&ct),
                    Arc::clone(&args[1]),
                ]);
                let x_av = ad_aval_shaped(&args[0], prov)?;
                let q = lax_bind_with_parent(
                    p.as_ref(),
                    &div_tr,
                    &[ct, Arc::clone(&args[1])],
                    &empty_params(),
                    prov,
                )?;
                let r = unbroadcast_ct(p.as_ref(), q, x_av.shape(), prov)?;
                Ok(vec![Some(r), None])
            }),
        );
    }
    // rem: dx - floor(x/y)*dy
    {
        let div_r = div_c.clone();
        let floor_r = floor.clone();
        let mul_r = mul_c.clone();
        let neg_r = neg_c2.clone();
        defjvp(
            &rem,
            vec![
                Some(Arc::new(|_parent, dx, _primals, _params, _prov| Ok(dx))),
                Some(Arc::new(move |parent, dy, primals, _params, prov| {
                    let q = lax_bind_with_parent(
                        parent,
                        &div_r,
                        &[Arc::clone(&primals[0]), Arc::clone(&primals[1])],
                        &empty_params(),
                        prov,
                    )?;
                    let fq = lax_bind_with_parent(parent, &floor_r, &[q], &empty_params(), prov)?;
                    let prod =
                        lax_bind_with_parent(parent, &mul_r, &[fq, dy], &empty_params(), prov)?;
                    lax_bind_with_parent(parent, &neg_r, &[prod], &empty_params(), prov)
                })),
            ],
        );
    }
    // pow
    {
        let sub_r = sub_c.clone();
        let pow_r = pow.clone();
        let mul_r = mul_c.clone();
        let log_r = log.clone();
        let pow_r2 = pow.clone();
        let mul_r2 = mul_c.clone();
        let mul_r3 = mul_c.clone();
        defjvp2(
            &pow,
            vec![
                Some(Arc::new(
                    move |parent, dx, _val_out, primals, _params, prov| {
                        let one = scalar_const_like(&primals[1], 1.0, prov)?;
                        let ym1 = lax_bind_with_parent(
                            parent,
                            &sub_r,
                            &[Arc::clone(&primals[1]), one],
                            &empty_params(),
                            prov,
                        )?;
                        let p1 = lax_bind_with_parent(
                            parent,
                            &pow_r,
                            &[Arc::clone(&primals[0]), ym1],
                            &empty_params(),
                            prov,
                        )?;
                        let y_p1 = lax_bind_with_parent(
                            parent,
                            &mul_r,
                            &[Arc::clone(&primals[1]), p1],
                            &empty_params(),
                            prov,
                        )?;
                        lax_bind_with_parent(parent, &mul_r, &[y_p1, dx], &empty_params(), prov)
                    },
                )),
                Some(Arc::new(
                    move |parent, dy, val_out, primals, _params, prov| {
                        let lx = lax_bind_with_parent(
                            parent,
                            &log_r,
                            &[Arc::clone(&primals[0])],
                            &empty_params(),
                            prov,
                        )?;
                        let prod = lax_bind_with_parent(
                            parent,
                            &mul_r2,
                            &[Arc::clone(val_out), lx],
                            &empty_params(),
                            prov,
                        )?;
                        let _ = &pow_r2;
                        lax_bind_with_parent(parent, &mul_r3, &[prod, dy], &empty_params(), prov)
                    },
                )),
            ],
        );
    }
    // integer_pow JVP
    {
        let mul_r = mul_c.clone();
        let ipow_r = integer_pow.clone();
        defjvp(
            &integer_pow,
            vec![Some(Arc::new(move |parent, dx, primals, params, prov| {
                let y = {
                    let g = params.read().expect("params lock poisoned");
                    g.get("y")
                        .and_then(|v| v.downcast_ref::<i64>().copied())
                        .unwrap_or(1)
                };
                if y == 0 {
                    return zeros_like_val(&dx, prov);
                }
                let k = scalar_const_like(&primals[0], y as f64, prov)?;
                let sub_p = make_params(vec![("y", Arc::new(y - 1))]);
                let pm1 = lax_bind_with_parent(
                    parent,
                    &ipow_r,
                    &[Arc::clone(&primals[0])],
                    &sub_p,
                    prov,
                )?;
                let scaled =
                    lax_bind_with_parent(parent, &mul_r, &[k, pm1], &empty_params(), prov)?;
                lax_bind_with_parent(parent, &mul_r, &[scaled, dx], &empty_params(), prov)
            }))],
        );
    }
    // max & min JVPs via select_n(gt/lt)
    {
        let gt_r = gt.clone();
        let lt_r = lt.clone();
        let sel_max = select_n.clone();
        let sel_min = select_n.clone();
        let bcast_max = broadcast_in_dim.clone();
        let bcast_min = broadcast_in_dim.clone();
        defjvp2(
            &max,
            vec![
                Some(Arc::new(
                    move |parent, dx, val_out, primals, _params, prov| {
                        let out_sh = ad_aval_shaped(val_out, prov)?;
                        let p0_sh = ad_aval_shaped(&primals[0], prov)?;
                        let bx = if p0_sh.shape() == out_sh.shape() {
                            dx
                        } else {
                            let bdims: Vec<usize> = (0..p0_sh.ndim()).collect();
                            let bp = make_params(vec![
                                ("shape", Arc::new(out_sh.shape().to_vec())),
                                ("broadcast_dimensions", Arc::new(bdims)),
                            ]);
                            lax_bind_with_parent(parent, &bcast_max, &[dx], &bp, prov)?
                        };
                        let pred = lax_bind_with_parent(
                            parent,
                            &gt_r,
                            &[Arc::clone(&primals[0]), Arc::clone(&primals[1])],
                            &empty_params(),
                            prov,
                        )?;
                        let z = zeros_like_val(val_out, prov)?;
                        lax_bind_with_parent(
                            parent,
                            &sel_max,
                            &[pred, z, bx],
                            &empty_params(),
                            prov,
                        )
                    },
                )),
                Some(Arc::new({
                    let gt_r2 = gt.clone();
                    let sel_r2 = select_n.clone();
                    let bcast_r2 = broadcast_in_dim.clone();
                    move |parent, dy, val_out, primals, _params, prov| {
                        let out_sh = ad_aval_shaped(val_out, prov)?;
                        let p1_sh = ad_aval_shaped(&primals[1], prov)?;
                        let by = if p1_sh.shape() == out_sh.shape() {
                            dy
                        } else {
                            let bdims: Vec<usize> = (0..p1_sh.ndim()).collect();
                            let bp = make_params(vec![
                                ("shape", Arc::new(out_sh.shape().to_vec())),
                                ("broadcast_dimensions", Arc::new(bdims)),
                            ]);
                            lax_bind_with_parent(parent, &bcast_r2, &[dy], &bp, prov)?
                        };
                        let pred = lax_bind_with_parent(
                            parent,
                            &gt_r2,
                            &[Arc::clone(&primals[0]), Arc::clone(&primals[1])],
                            &empty_params(),
                            prov,
                        )?;
                        let z = zeros_like_val(val_out, prov)?;
                        lax_bind_with_parent(parent, &sel_r2, &[pred, by, z], &empty_params(), prov)
                    }
                })),
            ],
        );
        defjvp2(
            &min,
            vec![
                Some(Arc::new(
                    move |parent, dx, val_out, primals, _params, prov| {
                        let out_sh = ad_aval_shaped(val_out, prov)?;
                        let p0_sh = ad_aval_shaped(&primals[0], prov)?;
                        let bx = if p0_sh.shape() == out_sh.shape() {
                            dx
                        } else {
                            let bdims: Vec<usize> = (0..p0_sh.ndim()).collect();
                            let bp = make_params(vec![
                                ("shape", Arc::new(out_sh.shape().to_vec())),
                                ("broadcast_dimensions", Arc::new(bdims)),
                            ]);
                            lax_bind_with_parent(parent, &bcast_min, &[dx], &bp, prov)?
                        };
                        let pred = lax_bind_with_parent(
                            parent,
                            &lt_r,
                            &[Arc::clone(&primals[0]), Arc::clone(&primals[1])],
                            &empty_params(),
                            prov,
                        )?;
                        let z = zeros_like_val(val_out, prov)?;
                        lax_bind_with_parent(
                            parent,
                            &sel_min,
                            &[pred, z, bx],
                            &empty_params(),
                            prov,
                        )
                    },
                )),
                Some(Arc::new({
                    let lt_r2 = lt.clone();
                    let sel_r2 = select_n.clone();
                    let bcast_r2 = broadcast_in_dim.clone();
                    move |parent, dy, val_out, primals, _params, prov| {
                        let out_sh = ad_aval_shaped(val_out, prov)?;
                        let p1_sh = ad_aval_shaped(&primals[1], prov)?;
                        let by = if p1_sh.shape() == out_sh.shape() {
                            dy
                        } else {
                            let bdims: Vec<usize> = (0..p1_sh.ndim()).collect();
                            let bp = make_params(vec![
                                ("shape", Arc::new(out_sh.shape().to_vec())),
                                ("broadcast_dimensions", Arc::new(bdims)),
                            ]);
                            lax_bind_with_parent(parent, &bcast_r2, &[dy], &bp, prov)?
                        };
                        let pred = lax_bind_with_parent(
                            parent,
                            &lt_r2,
                            &[Arc::clone(&primals[0]), Arc::clone(&primals[1])],
                            &empty_params(),
                            prov,
                        )?;
                        let z = zeros_like_val(val_out, prov)?;
                        lax_bind_with_parent(parent, &sel_r2, &[pred, by, z], &empty_params(), prov)
                    }
                })),
            ],
        );
    }
    // atan2(y, x): dy * x / (x^2+y^2), dx * (-y) / (x^2+y^2)
    {
        let sq_a = sq_c.clone();
        let add_a = add_c.clone();
        let mul_a = mul_c.clone();
        let div_a = div_c.clone();
        let sq_b = sq_c.clone();
        let add_b = add_c.clone();
        let mul_b = mul_c.clone();
        let neg_b = neg_c2.clone();
        let div_b = div_c.clone();
        defjvp(
            &atan2,
            vec![
                Some(Arc::new(move |parent, dy, primals, _params, prov| {
                    let y2 = lax_bind_with_parent(
                        parent,
                        &sq_a,
                        &[Arc::clone(&primals[0])],
                        &empty_params(),
                        prov,
                    )?;
                    let x2 = lax_bind_with_parent(
                        parent,
                        &sq_a,
                        &[Arc::clone(&primals[1])],
                        &empty_params(),
                        prov,
                    )?;
                    let denom =
                        lax_bind_with_parent(parent, &add_a, &[y2, x2], &empty_params(), prov)?;
                    let num = lax_bind_with_parent(
                        parent,
                        &mul_a,
                        &[dy, Arc::clone(&primals[1])],
                        &empty_params(),
                        prov,
                    )?;
                    lax_bind_with_parent(parent, &div_a, &[num, denom], &empty_params(), prov)
                })),
                Some(Arc::new(move |parent, dx, primals, _params, prov| {
                    let y2 = lax_bind_with_parent(
                        parent,
                        &sq_b,
                        &[Arc::clone(&primals[0])],
                        &empty_params(),
                        prov,
                    )?;
                    let x2 = lax_bind_with_parent(
                        parent,
                        &sq_b,
                        &[Arc::clone(&primals[1])],
                        &empty_params(),
                        prov,
                    )?;
                    let denom =
                        lax_bind_with_parent(parent, &add_b, &[y2, x2], &empty_params(), prov)?;
                    let ny = lax_bind_with_parent(
                        parent,
                        &neg_b,
                        &[Arc::clone(&primals[0])],
                        &empty_params(),
                        prov,
                    )?;
                    let num =
                        lax_bind_with_parent(parent, &mul_b, &[ny, dx], &empty_params(), prov)?;
                    lax_bind_with_parent(parent, &div_b, &[num, denom], &empty_params(), prov)
                })),
            ],
        );
    }
    // complex(x, y): JVP = complex(dx, dy); transpose = real(ct), imag(ct)
    {
        let comp_c = complex.clone();
        defjvp(
            &complex,
            vec![
                Some(Arc::new({
                    let c_r = comp_c.clone();
                    move |parent, dx, primals, _params, prov| {
                        let z = zeros_like_val(&primals[1], prov)?;
                        lax_bind_with_parent(parent, &c_r, &[dx, z], &empty_params(), prov)
                    }
                })),
                Some(Arc::new(move |parent, dy, primals, _params, prov| {
                    let z = zeros_like_val(&primals[0], prov)?;
                    lax_bind_with_parent(parent, &comp_c, &[z, dy], &empty_params(), prov)
                })),
            ],
        );
        let r_tr = real.clone();
        let i_tr = imag.clone();
        deflinear2(
            &complex,
            Arc::new(move |ct, args, _params, prov| {
                let p = super::super::interpreters::ad::detect_innermost_trace(&[Arc::clone(&ct)]);
                let a_av = ad_aval_shaped(&args[0], prov)?;
                let b_av = ad_aval_shaped(&args[1], prov)?;
                let ca = if is_undefined_primal(&args[0]) {
                    let re = lax_bind_with_parent(
                        p.as_ref(),
                        &r_tr,
                        &[Arc::clone(&ct)],
                        &empty_params(),
                        prov,
                    )?;
                    Some(unbroadcast_ct(p.as_ref(), re, a_av.shape(), prov)?)
                } else {
                    None
                };
                let cb = if is_undefined_primal(&args[1]) {
                    let im = lax_bind_with_parent(p.as_ref(), &i_tr, &[ct], &empty_params(), prov)?;
                    Some(unbroadcast_ct(p.as_ref(), im, b_av.shape(), prov)?)
                } else {
                    None
                };
                Ok(vec![ca, cb])
            }),
        );
    }

    // select_n AD
    {
        let sel_jvp = select_n.clone();
        let bcast_jvp = broadcast_in_dim.clone();
        register_jvp(
            &select_n,
            Arc::new(move |parent, primals, tangents, _params, prov| {
                let val_out =
                    lax_bind_with_parent(parent, &sel_jvp, primals, &empty_params(), prov)?;
                if tangents[1..].iter().all(is_zero) {
                    let z = p2tz_core(&val_out, prov)?;
                    return Ok((val_out, z));
                }
                let out_av = ad::typeof_core(prov, &val_out)?;
                let mut t_args = Vec::with_capacity(primals.len());
                t_args.push(Arc::clone(&primals[0]));
                for (c, t) in primals[1..].iter().zip(tangents[1..].iter()) {
                    if is_zero(t) {
                        t_args.push(ad_util::zeros_like_aval(&out_av, prov)?);
                    } else {
                        let c_av = ad_aval_shaped(c, prov)?;
                        let out_sh = out_av.downcast_ref::<ShapedArray>().unwrap();
                        if c_av.shape() == out_sh.shape() {
                            t_args.push(Arc::clone(t));
                        } else {
                            let bdims: Vec<usize> = (0..c_av.ndim()).collect();
                            let bp = make_params(vec![
                                ("shape", Arc::new(out_sh.shape().to_vec())),
                                ("broadcast_dimensions", Arc::new(bdims)),
                            ]);
                            t_args.push(lax_bind_with_parent(
                                parent,
                                &bcast_jvp,
                                &[Arc::clone(t)],
                                &bp,
                                prov,
                            )?);
                        }
                    }
                }
                let t_out = lax_bind_with_parent(parent, &sel_jvp, &t_args, &empty_params(), prov)?;
                Ok((val_out, t_out))
            }),
        );
        let sel_tr = select_n.clone();
        let eq_tr = eq.clone();
        register_transpose(
            &select_n,
            Arc::new(move |ct, args, _params, prov| {
                let which = &args[0];
                let which_av = ad_aval_shaped(which, prov)?;
                let p = super::super::interpreters::ad::detect_innermost_trace(&[
                    Arc::clone(&ct),
                    Arc::clone(which),
                ]);
                let zero = zeros_like_val(&ct, prov)?;
                let mut out_cts = vec![None];
                for (case_idx, arg) in args[1..].iter().enumerate() {
                    if !is_undefined_primal(arg) {
                        out_cts.push(None);
                        continue;
                    }
                    let mask = if which_av.dtype() == DType::Bool {
                        let b_lit = array_val(Array::from_scalar_bool(case_idx != 0));
                        lax_bind_with_parent(
                            p.as_ref(),
                            &eq_tr,
                            &[Arc::clone(which), b_lit],
                            &empty_params(),
                            prov,
                        )?
                    } else {
                        let i_lit = array_val(
                            Array::from_data(
                                vec![],
                                which_av.dtype(),
                                false,
                                ArrayData::from_i64_vec(&[case_idx as i64], which_av.dtype())
                                    .map_err(CoreIrError::Source)?,
                            )
                            .map_err(CoreIrError::Source)?,
                        );
                        lax_bind_with_parent(
                            p.as_ref(),
                            &eq_tr,
                            &[Arc::clone(which), i_lit],
                            &empty_params(),
                            prov,
                        )?
                    };
                    let masked = lax_bind_with_parent(
                        p.as_ref(),
                        &sel_tr,
                        &[mask, Arc::clone(&zero), Arc::clone(&ct)],
                        &empty_params(),
                        prov,
                    )?;
                    let arg_av = ad_aval_shaped(arg, prov)?;
                    out_cts.push(Some(unbroadcast_ct(
                        p.as_ref(),
                        masked,
                        arg_av.shape(),
                        prov,
                    )?));
                }
                Ok(out_cts)
            }),
        );
    }
    // clamp JVP: select(x < lo, d_lo, select(x > hi, d_hi, d_x))
    {
        let lt_r = lt.clone();
        let gt_r = gt.clone();
        let sel_r = select_n.clone();
        let clamp_jvp = clamp.clone();
        register_jvp(
            &clamp,
            Arc::new(move |parent, primals, tangents, _params, prov| {
                let val_out =
                    lax_bind_with_parent(parent, &clamp_jvp, primals, &empty_params(), prov)?;
                let out_av = ad::typeof_core(prov, &val_out)?;
                let mut t_b = Vec::with_capacity(3);
                for t in tangents {
                    if is_zero(t) {
                        t_b.push(ad_util::zeros_like_aval(&out_av, prov)?);
                    } else {
                        t_b.push(Arc::clone(t));
                    }
                }
                let is_hi = lax_bind_with_parent(
                    parent,
                    &gt_r,
                    &[Arc::clone(&primals[1]), Arc::clone(&primals[2])],
                    &empty_params(),
                    prov,
                )?;
                let mid = lax_bind_with_parent(
                    parent,
                    &sel_r,
                    &[is_hi, Arc::clone(&t_b[1]), Arc::clone(&t_b[2])],
                    &empty_params(),
                    prov,
                )?;
                let is_lo = lax_bind_with_parent(
                    parent,
                    &lt_r,
                    &[Arc::clone(&primals[1]), Arc::clone(&primals[0])],
                    &empty_params(),
                    prov,
                )?;
                let t_out = lax_bind_with_parent(
                    parent,
                    &sel_r,
                    &[is_lo, mid, Arc::clone(&t_b[0])],
                    &empty_params(),
                    prov,
                )?;
                Ok((val_out, t_out))
            }),
        );
    }

    // convert_element_type AD
    {
        let conv_j = convert_element_type.clone();
        let conv_t = convert_element_type.clone();
        register_jvp(
            &convert_element_type,
            Arc::new(move |parent, primals, tangents, params, prov| {
                let val_out = lax_bind_with_parent(parent, &conv_j, primals, params, prov)?;
                let in_av = ad_aval_shaped(&primals[0], prov)?;
                let new_dtype = unbox_dtype_param(params, "new_dtype")?;
                let can_diff = matches!(
                    in_av.dtype().kind(),
                    DTypeKind::RealFloating | DTypeKind::ComplexFloating
                ) && matches!(
                    new_dtype.kind(),
                    DTypeKind::RealFloating | DTypeKind::ComplexFloating
                );
                if !can_diff || is_zero(&tangents[0]) {
                    let z = p2tz_core(&val_out, prov)?;
                    return Ok((val_out, z));
                }
                let dt = lax_bind_with_parent(
                    parent,
                    &conv_j,
                    &[Arc::clone(&tangents[0])],
                    params,
                    prov,
                )?;
                Ok((val_out, dt))
            }),
        );
        register_transpose(
            &convert_element_type,
            Arc::new(move |ct, args, params, prov| {
                let in_av = ad_aval_shaped(&args[0], prov)?;
                let new_dtype = unbox_dtype_param(params, "new_dtype")?;
                let can_diff = matches!(
                    in_av.dtype().kind(),
                    DTypeKind::RealFloating | DTypeKind::ComplexFloating
                ) && matches!(
                    new_dtype.kind(),
                    DTypeKind::RealFloating | DTypeKind::ComplexFloating
                );
                if !can_diff {
                    return Ok(vec![Some(Arc::new(Zero::new(AbstractValueRef::new(
                        in_av,
                    ))))]);
                }
                let p = super::super::interpreters::ad::detect_innermost_trace(
                    std::slice::from_ref(&ct),
                );
                let tp = make_params(vec![
                    ("new_dtype", Arc::new(in_av.dtype())),
                    ("weak_type", Arc::new(in_av.weak_type())),
                ]);
                let back = lax_bind_with_parent(p.as_ref(), &conv_t, &[ct], &tp, prov)?;
                Ok(vec![Some(back)])
            }),
        );
    }

    // reduce_sum AD + Batching
    {
        let bcast_tr = broadcast_in_dim.clone();
        deflinear2(
            &reduce_sum,
            Arc::new(move |ct, args, params, prov| {
                let p = super::super::interpreters::ad::detect_innermost_trace(
                    std::slice::from_ref(&ct),
                );
                let axes = unbox_usize_vec_param(params, "axes")?;
                let x_av = ad_aval_shaped(&args[0], prov)?;
                let keep_dims: Vec<usize> =
                    (0..x_av.ndim()).filter(|i| !axes.contains(i)).collect();
                let bp = make_params(vec![
                    ("shape", Arc::new(x_av.shape().to_vec())),
                    ("broadcast_dimensions", Arc::new(keep_dims)),
                ]);
                Ok(vec![Some(lax_bind_with_parent(
                    p.as_ref(),
                    &bcast_tr,
                    &[ct],
                    &bp,
                    prov,
                )?)])
            }),
        );
        let rsum_b = reduce_sum.clone();
        register_fancy_batcher(
            &reduce_sum,
            Arc::new(move |parent, _axis_data, args, dims, params, prov| {
                let d0 = &dims[0];
                let axes = unbox_usize_vec_param(params, "axes")?;
                let pref = PrimitiveRef::from(&rsum_b);
                if d0.is_not_mapped() {
                    let o = bind_batch_primitive_with_parent(parent, &pref, args, params, prov)?;
                    return Ok((o, vec![BatchDim::NotMapped]));
                }
                let x = bdim_at_front(parent, Arc::clone(&args[0]), d0, 1, None, prov)?;
                let shifted_axes: Vec<usize> = axes.into_iter().map(|a| a + 1).collect();
                let bp = make_params(vec![("axes", Arc::new(shifted_axes))]);
                let o = bind_batch_primitive_with_parent(parent, &pref, &[x], &bp, prov)?;
                Ok((o, vec![BatchDim::Axis(0)]))
            }),
        );
    }

    // broadcast_in_dim AD + Batching
    {
        let rsum_tr = reduce_sum.clone();
        let rshp_tr = reshape.clone();
        deflinear2(
            &broadcast_in_dim,
            Arc::new(move |ct, args, params, prov| {
                let p = super::super::interpreters::ad::detect_innermost_trace(
                    std::slice::from_ref(&ct),
                );
                let bdims = unbox_usize_vec_param(params, "broadcast_dimensions")?;
                let in_av = ad_aval_shaped(&args[0], prov)?;
                let ct_av = ad_aval_shaped(&ct, prov)?;
                let in_shape = in_av.shape();
                let ct_rank = ct_av.ndim();
                let mut axes_to_sum = Vec::new();
                for ax in 0..ct_rank {
                    if let Some(pos) = bdims.iter().position(|&b| b == ax) {
                        if in_shape[pos] == 1 && ct_av.shape()[ax] != 1 {
                            axes_to_sum.push(ax);
                        }
                    } else {
                        axes_to_sum.push(ax);
                    }
                }
                let summed = if axes_to_sum.is_empty() {
                    ct
                } else {
                    let sp = make_params(vec![("axes", Arc::new(axes_to_sum))]);
                    lax_bind_with_parent(p.as_ref(), &rsum_tr, &[ct], &sp, prov)?
                };
                let sum_av = ad_aval_shaped(&summed, prov)?;
                let res = if sum_av.shape() == in_shape {
                    summed
                } else {
                    let rp = make_params(vec![("new_sizes", Arc::new(in_shape.to_vec()))]);
                    lax_bind_with_parent(p.as_ref(), &rshp_tr, &[summed], &rp, prov)?
                };
                Ok(vec![Some(res)])
            }),
        );
        let bcast_b = broadcast_in_dim.clone();
        register_fancy_batcher(
            &broadcast_in_dim,
            Arc::new(move |parent, axis_data, args, dims, params, prov| {
                let d0 = &dims[0];
                let out_shape = unbox_usize_vec_param(params, "shape")?;
                let bdims = unbox_usize_vec_param(params, "broadcast_dimensions")?;
                let pref = PrimitiveRef::from(&bcast_b);
                let Some(_ax) = d0.as_axis() else {
                    let o = bind_batch_primitive_with_parent(parent, &pref, args, params, prov)?;
                    return Ok((o, vec![BatchDim::NotMapped]));
                };
                let x =
                    bdim_at_front(parent, Arc::clone(&args[0]), d0, axis_data.size, None, prov)?;
                let mut new_shape = Vec::with_capacity(out_shape.len() + 1);
                new_shape.push(axis_data.size);
                new_shape.extend(out_shape);
                let mut new_bdims = Vec::with_capacity(bdims.len() + 1);
                new_bdims.push(0);
                new_bdims.extend(bdims.into_iter().map(|d| d + 1));
                let bp = make_params(vec![
                    ("shape", Arc::new(new_shape)),
                    ("broadcast_dimensions", Arc::new(new_bdims)),
                ]);
                let o = bind_batch_primitive_with_parent(parent, &pref, &[x], &bp, prov)?;
                Ok((o, vec![BatchDim::Axis(0)]))
            }),
        );
    }

    // reshape AD + Batching
    {
        let rshp_tr = reshape.clone();
        deflinear2(
            &reshape,
            Arc::new(move |ct, args, params, prov| {
                let p = super::super::interpreters::ad::detect_innermost_trace(
                    std::slice::from_ref(&ct),
                );
                let in_av = ad_aval_shaped(&args[0], prov)?;
                let dims = {
                    let g = params.read().expect("params lock poisoned");
                    g.get("dimensions")
                        .and_then(|v| v.downcast_ref::<Option<Vec<usize>>>().cloned())
                        .flatten()
                };
                let inv_dims = dims.map(|perm| {
                    let mut inv = vec![0usize; perm.len()];
                    for (i, &ax) in perm.iter().enumerate() {
                        inv[ax] = i;
                    }
                    inv
                });
                let target = if let Some(ref inv) = inv_dims {
                    // First reshape into intermediate permuted shape, then invert permutation
                    let mut perm_inv = vec![0usize; inv.len()];
                    for (i, &ax) in inv.iter().enumerate() {
                        perm_inv[ax] = i;
                    }
                    let inter_shape: Vec<usize> =
                        perm_inv.iter().map(|&ax| in_av.shape()[ax]).collect();
                    let p1 = make_params(vec![("new_sizes", Arc::new(inter_shape))]);
                    let mid = lax_bind_with_parent(p.as_ref(), &rshp_tr, &[ct], &p1, prov)?;
                    let p2 = make_params(vec![
                        ("new_sizes", Arc::new(in_av.shape().to_vec())),
                        ("dimensions", Arc::new(Some(inv.clone()))),
                    ]);
                    lax_bind_with_parent(p.as_ref(), &rshp_tr, &[mid], &p2, prov)?
                } else {
                    let rp = make_params(vec![("new_sizes", Arc::new(in_av.shape().to_vec()))]);
                    lax_bind_with_parent(p.as_ref(), &rshp_tr, &[ct], &rp, prov)?
                };
                Ok(vec![Some(target)])
            }),
        );
        let rshp_b = reshape.clone();
        register_fancy_batcher(
            &reshape,
            Arc::new(move |parent, axis_data, args, dims, params, prov| {
                let d0 = &dims[0];
                let pref = PrimitiveRef::from(&rshp_b);
                if d0.is_not_mapped() {
                    let o = bind_batch_primitive_with_parent(parent, &pref, args, params, prov)?;
                    return Ok((o, vec![BatchDim::NotMapped]));
                }
                let new_sizes = unbox_usize_vec_param(params, "new_sizes")?;
                let perm_opt = {
                    let g = params.read().expect("params lock poisoned");
                    g.get("dimensions")
                        .and_then(|v| v.downcast_ref::<Option<Vec<usize>>>().cloned())
                        .flatten()
                };
                let x =
                    bdim_at_front(parent, Arc::clone(&args[0]), d0, axis_data.size, None, prov)?;
                let mut b_sizes = Vec::with_capacity(new_sizes.len() + 1);
                b_sizes.push(axis_data.size);
                b_sizes.extend(new_sizes);
                let b_dims = perm_opt.map(|p| {
                    let mut out = Vec::with_capacity(p.len() + 1);
                    out.push(0);
                    out.extend(p.into_iter().map(|i| i + 1));
                    out
                });
                let bp = make_params(vec![
                    ("new_sizes", Arc::new(b_sizes)),
                    ("dimensions", Arc::new(b_dims)),
                ]);
                let o = bind_batch_primitive_with_parent(parent, &pref, &[x], &bp, prov)?;
                Ok((o, vec![BatchDim::Axis(0)]))
            }),
        );
    }

    // transpose AD + Batching
    {
        let tr_t = transpose.clone();
        deflinear2(
            &transpose,
            Arc::new(move |ct, _args, params, prov| {
                let p = super::super::interpreters::ad::detect_innermost_trace(
                    std::slice::from_ref(&ct),
                );
                let perm = unbox_usize_vec_param(params, "permutation")?;
                let mut inv = vec![0usize; perm.len()];
                for (i, &ax) in perm.iter().enumerate() {
                    inv[ax] = i;
                }
                let tp = make_params(vec![("permutation", Arc::new(inv))]);
                Ok(vec![Some(lax_bind_with_parent(
                    p.as_ref(),
                    &tr_t,
                    &[ct],
                    &tp,
                    prov,
                )?)])
            }),
        );
        let tr_b = transpose.clone();
        register_fancy_batcher(
            &transpose,
            Arc::new(move |parent, axis_data, args, dims, params, prov| {
                let d0 = &dims[0];
                let pref = PrimitiveRef::from(&tr_b);
                if d0.is_not_mapped() {
                    let o = bind_batch_primitive_with_parent(parent, &pref, args, params, prov)?;
                    return Ok((o, vec![BatchDim::NotMapped]));
                }
                let perm = unbox_usize_vec_param(params, "permutation")?;
                let x =
                    bdim_at_front(parent, Arc::clone(&args[0]), d0, axis_data.size, None, prov)?;
                let mut new_perm = Vec::with_capacity(perm.len() + 1);
                new_perm.push(0);
                new_perm.extend(perm.into_iter().map(|a| a + 1));
                let bp = make_params(vec![("permutation", Arc::new(new_perm))]);
                let o = bind_batch_primitive_with_parent(parent, &pref, &[x], &bp, prov)?;
                Ok((o, vec![BatchDim::Axis(0)]))
            }),
        );
    }

    // rev AD + Batching
    {
        let rev_t = rev.clone();
        deflinear2(
            &rev,
            Arc::new(move |ct, _args, params, prov| {
                let p = super::super::interpreters::ad::detect_innermost_trace(
                    std::slice::from_ref(&ct),
                );
                Ok(vec![Some(lax_bind_with_parent(
                    p.as_ref(),
                    &rev_t,
                    &[ct],
                    params,
                    prov,
                )?)])
            }),
        );
        let rev_b = rev.clone();
        register_fancy_batcher(
            &rev,
            Arc::new(move |parent, axis_data, args, dims, params, prov| {
                let d0 = &dims[0];
                let pref = PrimitiveRef::from(&rev_b);
                if d0.is_not_mapped() {
                    let o = bind_batch_primitive_with_parent(parent, &pref, args, params, prov)?;
                    return Ok((o, vec![BatchDim::NotMapped]));
                }
                let rdims = unbox_usize_vec_param(params, "dimensions")?;
                let x =
                    bdim_at_front(parent, Arc::clone(&args[0]), d0, axis_data.size, None, prov)?;
                let new_rdims: Vec<usize> = rdims.into_iter().map(|d| d + 1).collect();
                let bp = make_params(vec![("dimensions", Arc::new(new_rdims))]);
                let o = bind_batch_primitive_with_parent(parent, &pref, &[x], &bp, prov)?;
                Ok((o, vec![BatchDim::Axis(0)]))
            }),
        );
    }

    // squeeze AD + Batching
    {
        let rshp_sq = reshape.clone();
        deflinear2(
            &squeeze,
            Arc::new(move |ct, args, _params, prov| {
                let p = super::super::interpreters::ad::detect_innermost_trace(
                    std::slice::from_ref(&ct),
                );
                let in_av = ad_aval_shaped(&args[0], prov)?;
                let rp = make_params(vec![("new_sizes", Arc::new(in_av.shape().to_vec()))]);
                Ok(vec![Some(lax_bind_with_parent(
                    p.as_ref(),
                    &rshp_sq,
                    &[ct],
                    &rp,
                    prov,
                )?)])
            }),
        );
        let sq_b = squeeze.clone();
        register_fancy_batcher(
            &squeeze,
            Arc::new(move |parent, axis_data, args, dims, params, prov| {
                let d0 = &dims[0];
                let pref = PrimitiveRef::from(&sq_b);
                if d0.is_not_mapped() {
                    let o = bind_batch_primitive_with_parent(parent, &pref, args, params, prov)?;
                    return Ok((o, vec![BatchDim::NotMapped]));
                }
                let sdims = unbox_usize_vec_param(params, "dimensions")?;
                let x =
                    bdim_at_front(parent, Arc::clone(&args[0]), d0, axis_data.size, None, prov)?;
                let new_sdims: Vec<usize> = sdims.into_iter().map(|d| d + 1).collect();
                let bp = make_params(vec![("dimensions", Arc::new(new_sdims))]);
                let o = bind_batch_primitive_with_parent(parent, &pref, &[x], &bp, prov)?;
                Ok((o, vec![BatchDim::Axis(0)]))
            }),
        );
    }

    // concatenate AD + Batching
    {
        let slc_c = slice_internal.clone();
        deflinear2(
            &concatenate,
            Arc::new(move |ct, args, params, prov| {
                let p = super::super::interpreters::ad::detect_innermost_trace(
                    std::slice::from_ref(&ct),
                );
                let dim = unbox_usize_param(params, "dimension")?;
                let ct_av = ad_aval_shaped(&ct, prov)?;
                let strides = vec![1usize; ct_av.ndim()];
                let mut offset = 0usize;
                let mut out = Vec::with_capacity(args.len());
                for arg in args {
                    let av = ad_aval_shaped(arg, prov)?;
                    let len = av.shape()[dim];
                    if is_undefined_primal(arg) {
                        let mut starts = vec![0usize; ct_av.ndim()];
                        let mut limits = ct_av.shape().to_vec();
                        starts[dim] = offset;
                        limits[dim] = offset + len;
                        let sp = make_params(vec![
                            ("start_indices", Arc::new(starts)),
                            ("limit_indices", Arc::new(limits)),
                            ("strides", Arc::new(strides.clone())),
                        ]);
                        out.push(Some(lax_bind_with_parent(
                            p.as_ref(),
                            &slc_c,
                            &[Arc::clone(&ct)],
                            &sp,
                            prov,
                        )?));
                    } else {
                        out.push(None);
                    }
                    offset += len;
                }
                Ok(out)
            }),
        );
        let cat_b = concatenate.clone();
        register_fancy_batcher(
            &concatenate,
            Arc::new(move |parent, axis_data, args, dims, params, prov| {
                let dim = unbox_usize_param(params, "dimension")?;
                let pref = PrimitiveRef::from(&cat_b);
                if dims.iter().all(BatchDim::is_not_mapped) {
                    let o = bind_batch_primitive_with_parent(parent, &pref, args, params, prov)?;
                    return Ok((o, vec![BatchDim::NotMapped]));
                }
                let mut front_args = Vec::with_capacity(args.len());
                for (a, d) in args.iter().zip(dims.iter()) {
                    front_args.push(bdim_at_front(
                        parent,
                        Arc::clone(a),
                        d,
                        axis_data.size,
                        None,
                        prov,
                    )?);
                }
                let bp = make_params(vec![("dimension", Arc::new(dim + 1))]);
                let o = bind_batch_primitive_with_parent(parent, &pref, &front_args, &bp, prov)?;
                Ok((o, vec![BatchDim::Axis(0)]))
            }),
        );
    }

    // iota Batching (never has mapped inputs, handles unmapped)
    {
        let iota_b = iota.clone();
        register_fancy_batcher(
            &iota,
            Arc::new(move |parent, _axis_data, args, _dims, params, prov| {
                let o = bind_batch_primitive_with_parent(
                    parent,
                    &PrimitiveRef::from(&iota_b),
                    args,
                    params,
                    prov,
                )?;
                Ok((o, vec![BatchDim::NotMapped]))
            }),
        );
    }

    // slice_internal Batching
    {
        let slc_b = slice_internal.clone();
        register_fancy_batcher(
            &slice_internal,
            Arc::new(move |parent, axis_data, args, dims, params, prov| {
                let d0 = &dims[0];
                let pref = PrimitiveRef::from(&slc_b);
                if d0.is_not_mapped() {
                    let o = bind_batch_primitive_with_parent(parent, &pref, args, params, prov)?;
                    return Ok((o, vec![BatchDim::NotMapped]));
                }
                let mut starts = vec![0usize];
                starts.extend(unbox_usize_vec_param(params, "start_indices")?);
                let mut limits = vec![axis_data.size];
                limits.extend(unbox_usize_vec_param(params, "limit_indices")?);
                let mut strides = vec![1usize];
                strides.extend(unbox_usize_vec_param(params, "strides")?);
                let x =
                    bdim_at_front(parent, Arc::clone(&args[0]), d0, axis_data.size, None, prov)?;
                let bp = make_params(vec![
                    ("start_indices", Arc::new(starts)),
                    ("limit_indices", Arc::new(limits)),
                    ("strides", Arc::new(strides)),
                ]);
                let o = bind_batch_primitive_with_parent(parent, &pref, &[x], &bp, prov)?;
                Ok((o, vec![BatchDim::Axis(0)]))
            }),
        );
    }

    LaxCorePrims {
        neg,
        abs,
        sign,
        conj,
        real,
        imag,
        exp,
        expm1,
        exp2,
        log,
        log1p,
        sqrt,
        rsqrt,
        cbrt,
        square,
        sin,
        cos,
        tan,
        asin,
        acos,
        atan,
        sinh,
        cosh,
        tanh,
        asinh,
        acosh,
        atanh,
        floor,
        ceil,
        round,
        is_finite,
        logistic,
        erf,
        erfc,
        bitwise_not,
        add,
        sub,
        mul,
        div,
        rem,
        pow,
        integer_pow,
        max,
        min,
        atan2,
        complex,
        eq,
        ne,
        lt,
        le,
        gt,
        ge,
        bitwise_and,
        bitwise_or,
        bitwise_xor,
        shift_left,
        shift_right_arithmetic,
        shift_right_logical,
        select_n,
        clamp,
        convert_element_type,
        bitcast_convert_type,
        reduce_sum,
        broadcast_in_dim,
        reshape,
        transpose,
        rev,
        squeeze,
        concatenate,
        iota,
        slice: slice_internal,
    }
});

// Public Primitive accessors (for MLIR lowering, tests, etc.)
pub fn neg_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.neg
}
pub fn abs_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.abs
}
pub fn sign_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.sign
}
pub fn conj_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.conj
}
pub fn real_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.real
}
pub fn imag_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.imag
}
pub fn exp_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.exp
}
pub fn expm1_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.expm1
}
pub fn exp2_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.exp2
}
pub fn log_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.log
}
pub fn log1p_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.log1p
}
pub fn sqrt_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.sqrt
}
pub fn rsqrt_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.rsqrt
}
pub fn cbrt_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.cbrt
}
pub fn square_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.square
}
pub fn sin_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.sin
}
pub fn cos_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.cos
}
pub fn tan_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.tan
}
pub fn asin_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.asin
}
pub fn acos_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.acos
}
pub fn atan_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.atan
}
pub fn sinh_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.sinh
}
pub fn cosh_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.cosh
}
pub fn tanh_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.tanh
}
pub fn asinh_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.asinh
}
pub fn acosh_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.acosh
}
pub fn atanh_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.atanh
}
pub fn floor_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.floor
}
pub fn ceil_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.ceil
}
pub fn round_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.round
}
pub fn is_finite_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.is_finite
}
pub fn logistic_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.logistic
}
pub fn erf_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.erf
}
pub fn erfc_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.erfc
}
pub fn bitwise_not_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.bitwise_not
}
pub fn add_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.add
}
pub fn sub_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.sub
}
pub fn mul_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.mul
}
pub fn div_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.div
}
pub fn rem_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.rem
}
pub fn pow_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.pow
}
pub fn integer_pow_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.integer_pow
}
pub fn max_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.max
}
pub fn min_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.min
}
pub fn atan2_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.atan2
}
pub fn complex_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.complex
}
pub fn eq_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.eq
}
pub fn ne_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.ne
}
pub fn lt_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.lt
}
pub fn le_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.le
}
pub fn gt_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.gt
}
pub fn ge_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.ge
}
pub fn bitwise_and_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.bitwise_and
}
pub fn bitwise_or_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.bitwise_or
}
pub fn bitwise_xor_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.bitwise_xor
}
pub fn shift_left_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.shift_left
}
pub fn shift_right_arithmetic_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.shift_right_arithmetic
}
pub fn shift_right_logical_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.shift_right_logical
}
pub fn select_n_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.select_n
}
pub fn clamp_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.clamp
}
pub fn convert_element_type_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.convert_element_type
}
pub fn bitcast_convert_type_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.bitcast_convert_type
}
pub fn reduce_sum_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.reduce_sum
}
pub fn broadcast_in_dim_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.broadcast_in_dim
}
pub fn reshape_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.reshape
}
pub fn transpose_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.transpose
}
pub fn rev_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.rev
}
pub fn squeeze_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.squeeze
}
pub fn concatenate_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.concatenate
}
pub fn iota_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.iota
}
pub fn slice_p() -> &'static Primitive {
    &LAX_CORE_PRIMS.slice
}

// ---------------------------------------------------------------------------
// Public `jax::lax` Functional API
// ---------------------------------------------------------------------------

macro_rules! def_unary_api {
    ($fn_name:ident, $prim_fn:ident) => {
        pub fn $fn_name(x: &CoreIrValue) -> Result<CoreIrValue, SourceError> {
            lax_bind($prim_fn(), &[Arc::clone(x)], empty_params())
        }
    };
}

macro_rules! def_binary_api {
    ($fn_name:ident, $prim_fn:ident) => {
        pub fn $fn_name(x: &CoreIrValue, y: &CoreIrValue) -> Result<CoreIrValue, SourceError> {
            lax_bind($prim_fn(), &[Arc::clone(x), Arc::clone(y)], empty_params())
        }
    };
}

def_unary_api!(neg, neg_p);
def_unary_api!(abs, abs_p);
def_unary_api!(sign, sign_p);
def_unary_api!(conj, conj_p);
def_unary_api!(real, real_p);
def_unary_api!(imag, imag_p);
def_unary_api!(exp, exp_p);
def_unary_api!(expm1, expm1_p);
def_unary_api!(exp2, exp2_p);
def_unary_api!(log, log_p);
def_unary_api!(log1p, log1p_p);
def_unary_api!(sqrt, sqrt_p);
def_unary_api!(rsqrt, rsqrt_p);
def_unary_api!(cbrt, cbrt_p);
def_unary_api!(square, square_p);
def_unary_api!(sin, sin_p);
def_unary_api!(cos, cos_p);
def_unary_api!(tan, tan_p);
def_unary_api!(asin, asin_p);
def_unary_api!(acos, acos_p);
def_unary_api!(atan, atan_p);
def_unary_api!(sinh, sinh_p);
def_unary_api!(cosh, cosh_p);
def_unary_api!(tanh, tanh_p);
def_unary_api!(asinh, asinh_p);
def_unary_api!(acosh, acosh_p);
def_unary_api!(atanh, atanh_p);
def_unary_api!(floor, floor_p);
def_unary_api!(ceil, ceil_p);
def_unary_api!(round, round_p);
def_unary_api!(is_finite, is_finite_p);
def_unary_api!(logistic, logistic_p);
def_unary_api!(erf, erf_p);
def_unary_api!(erfc, erfc_p);
def_unary_api!(bitwise_not, bitwise_not_p);

def_binary_api!(add, add_p);
def_binary_api!(sub, sub_p);
def_binary_api!(mul, mul_p);
def_binary_api!(div, div_p);
def_binary_api!(rem, rem_p);
def_binary_api!(pow, pow_p);
def_binary_api!(max, max_p);
def_binary_api!(min, min_p);
def_binary_api!(atan2, atan2_p);
def_binary_api!(complex, complex_p);
def_binary_api!(eq, eq_p);
def_binary_api!(ne, ne_p);
def_binary_api!(lt, lt_p);
def_binary_api!(le, le_p);
def_binary_api!(gt, gt_p);
def_binary_api!(ge, ge_p);
def_binary_api!(bitwise_and, bitwise_and_p);
def_binary_api!(bitwise_or, bitwise_or_p);
def_binary_api!(bitwise_xor, bitwise_xor_p);
def_binary_api!(shift_left, shift_left_p);
def_binary_api!(shift_right_arithmetic, shift_right_arithmetic_p);
def_binary_api!(shift_right_logical, shift_right_logical_p);

pub fn integer_pow(x: &CoreIrValue, y: i64) -> Result<CoreIrValue, SourceError> {
    lax_bind(
        integer_pow_p(),
        &[Arc::clone(x)],
        make_params(vec![("y", Arc::new(y))]),
    )
}

pub fn select(
    pred: &CoreIrValue,
    on_true: &CoreIrValue,
    on_false: &CoreIrValue,
) -> Result<CoreIrValue, SourceError> {
    select_n(&[Arc::clone(pred), Arc::clone(on_false), Arc::clone(on_true)])
}

pub fn select_n(args: &[CoreIrValue]) -> Result<CoreIrValue, SourceError> {
    lax_bind(select_n_p(), args, empty_params())
}

pub fn clamp(
    min_val: &CoreIrValue,
    x: &CoreIrValue,
    max_val: &CoreIrValue,
) -> Result<CoreIrValue, SourceError> {
    lax_bind(
        clamp_p(),
        &[Arc::clone(min_val), Arc::clone(x), Arc::clone(max_val)],
        empty_params(),
    )
}

pub fn convert_element_type(
    operand: &CoreIrValue,
    new_dtype: DType,
) -> Result<CoreIrValue, SourceError> {
    lax_bind(
        convert_element_type_p(),
        &[Arc::clone(operand)],
        make_params(vec![
            ("new_dtype", Arc::new(new_dtype)),
            ("weak_type", Arc::new(false)),
        ]),
    )
}

pub fn bitcast_convert_type(
    operand: &CoreIrValue,
    new_dtype: DType,
) -> Result<CoreIrValue, SourceError> {
    lax_bind(
        bitcast_convert_type_p(),
        &[Arc::clone(operand)],
        make_params(vec![("new_dtype", Arc::new(new_dtype))]),
    )
}

pub fn stop_gradient(x: &CoreIrValue) -> Result<CoreIrValue, SourceError> {
    lax_bind(ad_util::stop_gradient_p(), &[Arc::clone(x)], empty_params())
}

pub fn reduce_sum(operand: &CoreIrValue, axes: &[isize]) -> Result<CoreIrValue, SourceError> {
    let prov = super::super::array::default_array_provider();
    let aval = ad::typeof_core(prov.as_ref(), operand)
        .map_err(|e| SourceError::new(SourceErrorClass::RuntimeError, e.to_string()))?;
    let shaped = aval.downcast_ref::<ShapedArray>().ok_or_else(|| {
        SourceError::new(
            SourceErrorClass::TypeError,
            "expected ShapedArray in reduce_sum",
        )
    })?;
    let mut norm = Vec::with_capacity(axes.len());
    for &ax in axes {
        let u = canonicalize_axis(ax, shaped.ndim())?;
        if norm.contains(&u) {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                format!("duplicate reduction axis {ax}"),
            ));
        }
        norm.push(u);
    }
    norm.sort_unstable();
    lax_bind(
        reduce_sum_p(),
        &[Arc::clone(operand)],
        make_params(vec![("axes", Arc::new(norm))]),
    )
}

pub fn broadcast_in_dim(
    operand: &CoreIrValue,
    shape: &[usize],
    broadcast_dimensions: &[usize],
) -> Result<CoreIrValue, SourceError> {
    lax_bind(
        broadcast_in_dim_p(),
        &[Arc::clone(operand)],
        make_params(vec![
            ("shape", Arc::new(shape.to_vec())),
            (
                "broadcast_dimensions",
                Arc::new(broadcast_dimensions.to_vec()),
            ),
        ]),
    )
}

pub fn reshape(
    operand: &CoreIrValue,
    new_sizes: &[usize],
    dimensions: Option<&[usize]>,
) -> Result<CoreIrValue, SourceError> {
    lax_bind(
        reshape_p(),
        &[Arc::clone(operand)],
        make_params(vec![
            ("new_sizes", Arc::new(new_sizes.to_vec())),
            ("dimensions", Arc::new(dimensions.map(<[usize]>::to_vec))),
        ]),
    )
}

pub fn transpose(operand: &CoreIrValue, permutation: &[usize]) -> Result<CoreIrValue, SourceError> {
    lax_bind(
        transpose_p(),
        &[Arc::clone(operand)],
        make_params(vec![("permutation", Arc::new(permutation.to_vec()))]),
    )
}

pub fn rev(operand: &CoreIrValue, dimensions: &[isize]) -> Result<CoreIrValue, SourceError> {
    let prov = super::super::array::default_array_provider();
    let aval = ad::typeof_core(prov.as_ref(), operand)
        .map_err(|e| SourceError::new(SourceErrorClass::RuntimeError, e.to_string()))?;
    let shaped = aval.downcast_ref::<ShapedArray>().ok_or_else(|| {
        SourceError::new(SourceErrorClass::TypeError, "expected ShapedArray in rev")
    })?;
    let mut norm = Vec::with_capacity(dimensions.len());
    for &d in dimensions {
        norm.push(canonicalize_axis(d, shaped.ndim())?);
    }
    lax_bind(
        rev_p(),
        &[Arc::clone(operand)],
        make_params(vec![("dimensions", Arc::new(norm))]),
    )
}

pub fn squeeze(operand: &CoreIrValue, dimensions: &[isize]) -> Result<CoreIrValue, SourceError> {
    let prov = super::super::array::default_array_provider();
    let aval = ad::typeof_core(prov.as_ref(), operand)
        .map_err(|e| SourceError::new(SourceErrorClass::RuntimeError, e.to_string()))?;
    let shaped = aval.downcast_ref::<ShapedArray>().ok_or_else(|| {
        SourceError::new(
            SourceErrorClass::TypeError,
            "expected ShapedArray in squeeze",
        )
    })?;
    let mut norm = Vec::with_capacity(dimensions.len());
    for &d in dimensions {
        norm.push(canonicalize_axis(d, shaped.ndim())?);
    }
    lax_bind(
        squeeze_p(),
        &[Arc::clone(operand)],
        make_params(vec![("dimensions", Arc::new(norm))]),
    )
}

pub fn expand_dims(x: &CoreIrValue, dimensions: &[isize]) -> Result<CoreIrValue, SourceError> {
    let prov = super::super::array::default_array_provider();
    let aval = ad::typeof_core(prov.as_ref(), x)
        .map_err(|e| SourceError::new(SourceErrorClass::RuntimeError, e.to_string()))?;
    let shaped = aval.downcast_ref::<ShapedArray>().ok_or_else(|| {
        SourceError::new(
            SourceErrorClass::TypeError,
            "expected ShapedArray in expand_dims",
        )
    })?;
    let out_rank = shaped.ndim() + dimensions.len();
    let mut norm = Vec::with_capacity(dimensions.len());
    for &d in dimensions {
        let u = canonicalize_axis(d, out_rank)?;
        if norm.contains(&u) {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                format!("duplicate expand_dims axis {d}"),
            ));
        }
        norm.push(u);
    }
    norm.sort_unstable();
    let mut out_shape = Vec::with_capacity(out_rank);
    let mut bdims = Vec::with_capacity(shaped.ndim());
    let mut in_i = 0usize;
    for ax in 0..out_rank {
        if norm.contains(&ax) {
            out_shape.push(1);
        } else {
            out_shape.push(shaped.shape()[in_i]);
            bdims.push(ax);
            in_i += 1;
        }
    }
    broadcast_in_dim(x, &out_shape, &bdims)
}

pub fn concatenate(operands: &[CoreIrValue], dimension: isize) -> Result<CoreIrValue, SourceError> {
    if operands.is_empty() {
        return Err(SourceError::new(
            SourceErrorClass::ValueError,
            "concatenate requires at least one operand",
        ));
    }
    let prov = super::super::array::default_array_provider();
    let aval = ad::typeof_core(prov.as_ref(), &operands[0])
        .map_err(|e| SourceError::new(SourceErrorClass::RuntimeError, e.to_string()))?;
    let shaped = aval.downcast_ref::<ShapedArray>().ok_or_else(|| {
        SourceError::new(
            SourceErrorClass::TypeError,
            "expected ShapedArray in concatenate",
        )
    })?;
    let dim = canonicalize_axis(dimension, shaped.ndim())?;
    lax_bind(
        concatenate_p(),
        operands,
        make_params(vec![("dimension", Arc::new(dim))]),
    )
}

pub fn iota(dtype: DType, size: usize) -> Result<CoreIrValue, SourceError> {
    broadcasted_iota(dtype, &[size], 0)
}

pub fn broadcasted_iota(
    dtype: DType,
    shape: &[usize],
    dimension: usize,
) -> Result<CoreIrValue, SourceError> {
    if dimension >= shape.len() {
        return Err(SourceError::new(
            SourceErrorClass::ValueError,
            format!("iota dimension {dimension} out of bounds for shape {shape:?}"),
        ));
    }
    lax_bind(
        iota_p(),
        &[],
        make_params(vec![
            ("dtype", Arc::new(dtype)),
            ("shape", Arc::new(shape.to_vec())),
            ("dimension", Arc::new(dimension)),
        ]),
    )
}

// ---------------------------------------------------------------------------
// Slice F3 Part 2: Reductions, Cumulative/Sort, dot_general, and pad
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReduceOp {
    Prod,
    Max,
    Min,
    And,
    Or,
}

fn reduce_out_shape(shape: &[usize], axes: &[usize]) -> Result<Vec<usize>, CoreIrError> {
    let mut drop = vec![false; shape.len()];
    for &ax in axes {
        if ax >= shape.len() {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                format!("reduction axis {ax} out of bounds for rank {}", shape.len()),
            )));
        }
        drop[ax] = true;
    }
    Ok(shape
        .iter()
        .enumerate()
        .filter_map(|(i, &d)| (!drop[i]).then_some(d))
        .collect())
}

fn reduce_with_op(arr: &Array, axes: &[usize], op: ReduceOp) -> Result<Array, SourceError> {
    use super::super::array::{flat_to_coords, row_major_strides};
    let out_shape = reduce_out_shape(arr.shape(), axes).map_err(|e| {
        SourceError::new(
            e.source_class().unwrap_or(SourceErrorClass::ValueError),
            e.to_string(),
        )
    })?;
    let mut reduce_mask = vec![false; arr.ndim()];
    for &ax in axes {
        reduce_mask[ax] = true;
    }
    let out_size: usize = out_shape.iter().product();
    let out_strides = row_major_strides(&out_shape);
    let in_size = arr.size();
    let map_out_idx = |flat: usize| -> usize {
        let in_coords = flat_to_coords(flat, arr.shape());
        let mut out_idx = 0usize;
        let mut k = 0usize;
        for (ax, &c) in in_coords.iter().enumerate() {
            if !reduce_mask[ax] {
                out_idx += c * out_strides[k];
                k += 1;
            }
        }
        out_idx
    };

    let data = match op {
        ReduceOp::And | ReduceOp::Or => {
            let init = matches!(op, ReduceOp::And);
            if arr.dtype() == DType::Bool {
                let vals = arr.data().to_bool_vec();
                let mut acc = vec![init; out_size];
                for (flat, &v) in vals.iter().enumerate() {
                    let oi = map_out_idx(flat);
                    acc[oi] = if matches!(op, ReduceOp::And) {
                        acc[oi] && v
                    } else {
                        acc[oi] || v
                    };
                }
                ArrayData::Bool(acc)
            } else {
                let vals = arr.data().to_i64_vec();
                let mut acc = vec![
                    if matches!(op, ReduceOp::And) {
                        !0_i64
                    } else {
                        0_i64
                    };
                    out_size
                ];
                for (flat, &v) in vals.iter().enumerate() {
                    let oi = map_out_idx(flat);
                    acc[oi] = if matches!(op, ReduceOp::And) {
                        acc[oi] & v
                    } else {
                        acc[oi] | v
                    };
                }
                ArrayData::from_i64_vec(&acc, arr.dtype())?
            }
        }
        ReduceOp::Prod => {
            if arr.dtype().kind() == DTypeKind::ComplexFloating {
                let vals = arr.data().to_c128_vec();
                let mut acc = vec![[1.0_f64, 0.0_f64]; out_size];
                for (flat, &v) in vals.iter().enumerate() {
                    let oi = map_out_idx(flat);
                    acc[oi] = c_mul(acc[oi], v);
                }
                ArrayData::from_c128_vec(&acc, arr.dtype())?
            } else if matches!(
                arr.dtype().kind(),
                DTypeKind::SignedInteger | DTypeKind::UnsignedInteger
            ) {
                let vals = arr.data().to_i64_vec();
                let mut acc = vec![1_i64; out_size];
                for (flat, &v) in vals.iter().enumerate() {
                    let oi = map_out_idx(flat);
                    acc[oi] = acc[oi].wrapping_mul(v);
                }
                ArrayData::from_i64_vec(&acc, arr.dtype())?
            } else {
                let vals = arr.data().to_f64_vec();
                let mut acc = vec![1.0_f64; out_size];
                for (flat, &v) in vals.iter().enumerate() {
                    let oi = map_out_idx(flat);
                    acc[oi] *= v;
                }
                ArrayData::from_f64_vec(&acc, arr.dtype())?
            }
        }
        ReduceOp::Max | ReduceOp::Min => {
            let is_max = matches!(op, ReduceOp::Max);
            if matches!(
                arr.dtype().kind(),
                DTypeKind::SignedInteger | DTypeKind::UnsignedInteger | DTypeKind::Bool
            ) {
                let init = if is_max { i64::MIN } else { i64::MAX };
                let vals = arr.data().to_i64_vec();
                let mut acc = vec![init; out_size];
                for (flat, &v) in vals.iter().enumerate() {
                    let oi = map_out_idx(flat);
                    acc[oi] = if is_max {
                        acc[oi].max(v)
                    } else {
                        acc[oi].min(v)
                    };
                }
                let _ = in_size;
                ArrayData::from_i64_vec(&acc, arr.dtype())?
            } else {
                let init = if is_max {
                    f64::NEG_INFINITY
                } else {
                    f64::INFINITY
                };
                let vals = arr.data().to_f64_vec();
                let mut acc = vec![init; out_size];
                for (flat, &v) in vals.iter().enumerate() {
                    let oi = map_out_idx(flat);
                    acc[oi] = if acc[oi].is_nan() || v.is_nan() {
                        f64::NAN
                    } else if is_max {
                        acc[oi].max(v)
                    } else {
                        acc[oi].min(v)
                    };
                }
                ArrayData::from_f64_vec(&acc, arr.dtype())?
            }
        }
    };
    Array::from_data(out_shape, arr.dtype(), arr.weak_type(), data)
}

#[derive(Clone, Copy)]
enum CumKind {
    Sum,
    Prod,
    Max,
    Min,
}

fn cum_with_op(
    arr: &Array,
    axis: usize,
    reverse: bool,
    kind: CumKind,
) -> Result<Array, SourceError> {
    use super::super::array::row_major_strides;
    arr.check_live()?;
    if axis >= arr.ndim() {
        return Err(SourceError::new(
            SourceErrorClass::ValueError,
            format!("cum axis {axis} out of bounds for rank {}", arr.ndim()),
        ));
    }
    let strides = row_major_strides(arr.shape());
    let stride = strides[axis];
    let ax_len = arr.shape()[axis];
    let total = arr.size();
    let step_idx = |base: usize, step: usize| -> usize {
        let t = if reverse { ax_len - 1 - step } else { step };
        base + t * stride
    };

    if matches!(
        arr.dtype().kind(),
        DTypeKind::SignedInteger | DTypeKind::UnsignedInteger
    ) {
        let src = arr.data().to_i64_vec();
        let mut out = src.clone();
        for flat in 0..total {
            if (flat / stride) % ax_len != 0 {
                continue;
            }
            let mut acc = match kind {
                CumKind::Sum => 0_i64,
                CumKind::Prod => 1_i64,
                CumKind::Max => i64::MIN,
                CumKind::Min => i64::MAX,
            };
            for s in 0..ax_len {
                let idx = step_idx(flat, s);
                acc = match kind {
                    CumKind::Sum => acc.wrapping_add(src[idx]),
                    CumKind::Prod => acc.wrapping_mul(src[idx]),
                    CumKind::Max => acc.max(src[idx]),
                    CumKind::Min => acc.min(src[idx]),
                };
                out[idx] = acc;
            }
        }
        let data = ArrayData::from_i64_vec(&out, arr.dtype())?;
        Array::from_data(arr.shape().to_vec(), arr.dtype(), arr.weak_type(), data)
    } else if arr.dtype().kind() == DTypeKind::ComplexFloating {
        let src = arr.data().to_c128_vec();
        let mut out = src.clone();
        for flat in 0..total {
            if (flat / stride) % ax_len != 0 {
                continue;
            }
            let mut acc = match kind {
                CumKind::Sum => [0.0, 0.0],
                CumKind::Prod => [1.0, 0.0],
                _ => [0.0, 0.0],
            };
            for s in 0..ax_len {
                let idx = step_idx(flat, s);
                acc = match kind {
                    CumKind::Sum => c_add(acc, src[idx]),
                    CumKind::Prod => c_mul(acc, src[idx]),
                    _ => src[idx],
                };
                out[idx] = acc;
            }
        }
        let data = ArrayData::from_c128_vec(&out, arr.dtype())?;
        Array::from_data(arr.shape().to_vec(), arr.dtype(), arr.weak_type(), data)
    } else {
        let src = arr.data().to_f64_vec();
        let mut out = src.clone();
        for flat in 0..total {
            if (flat / stride) % ax_len != 0 {
                continue;
            }
            let mut acc = match kind {
                CumKind::Sum => 0.0_f64,
                CumKind::Prod => 1.0_f64,
                CumKind::Max => f64::NEG_INFINITY,
                CumKind::Min => f64::INFINITY,
            };
            for s in 0..ax_len {
                let idx = step_idx(flat, s);
                acc = match kind {
                    CumKind::Sum => acc + src[idx],
                    CumKind::Prod => acc * src[idx],
                    CumKind::Max => acc.max(src[idx]),
                    CumKind::Min => acc.min(src[idx]),
                };
                out[idx] = acc;
            }
        }
        let data = ArrayData::from_f64_vec(&out, arr.dtype())?;
        Array::from_data(arr.shape().to_vec(), arr.dtype(), arr.weak_type(), data)
    }
}

fn arg_extrema_host(
    arr: &Array,
    axis: usize,
    is_max: bool,
    index_dtype: DType,
) -> Result<Array, SourceError> {
    use super::super::array::row_major_strides;
    arr.check_live()?;
    if axis >= arr.ndim() || arr.shape()[axis] == 0 {
        return Err(SourceError::new(
            SourceErrorClass::ValueError,
            format!(
                "argmax/argmin invalid axis {axis} for shape {:?}",
                arr.shape()
            ),
        ));
    }
    let mut out_shape = arr.shape().to_vec();
    let ax_len = out_shape.remove(axis);
    let out_size: usize = out_shape.iter().product();
    let strides = row_major_strides(arr.shape());
    let stride = strides[axis];
    let vals = arr.data().to_f64_vec();
    let mut out_idx_vals = Vec::with_capacity(out_size);
    for (flat, _) in vals.iter().enumerate() {
        if (flat / stride) % ax_len != 0 {
            continue;
        }
        let mut best_i = 0usize;
        let mut best_v = vals[flat];
        for k in 1..ax_len {
            let v = vals[flat + k * stride];
            let better = if is_max { v > best_v } else { v < best_v };
            if better {
                best_v = v;
                best_i = k;
            }
        }
        out_idx_vals.push(best_i as i64);
    }
    let data = ArrayData::from_i64_vec(&out_idx_vals, index_dtype)?;
    Array::from_data(out_shape, index_dtype, false, data)
}

fn sort_axis_host(arr: &Array, dimension: usize) -> Result<Array, SourceError> {
    use super::super::array::row_major_strides;
    arr.check_live()?;
    if dimension >= arr.ndim() {
        return Err(SourceError::new(
            SourceErrorClass::ValueError,
            format!(
                "sort dimension {dimension} out of bounds for rank {}",
                arr.ndim()
            ),
        ));
    }
    let ax_len = arr.shape()[dimension];
    let strides = row_major_strides(arr.shape());
    let stride = strides[dimension];
    let vals = arr.data().to_f64_vec();
    let mut out = vals.clone();
    for flat in 0..arr.size() {
        if (flat / stride) % ax_len != 0 {
            continue;
        }
        let mut slice_vals: Vec<f64> = (0..ax_len).map(|k| vals[flat + k * stride]).collect();
        slice_vals.sort_by(f64::total_cmp);
        for (k, v) in slice_vals.into_iter().enumerate() {
            out[flat + k * stride] = v;
        }
    }
    let data = ArrayData::from_f64_vec(&out, arr.dtype())?;
    Array::from_data(arr.shape().to_vec(), arr.dtype(), arr.weak_type(), data)
}

/// Dimension numbers descriptor for [`dot_general`]:
/// `((lhs_contract, rhs_contract), (lhs_batch, rhs_batch))`.
#[derive(Clone, Debug, Default, Eq, Hash, PartialEq)]
pub struct DotDimensionNumbers {
    pub lhs_contract: Vec<usize>,
    pub rhs_contract: Vec<usize>,
    pub lhs_batch: Vec<usize>,
    pub rhs_batch: Vec<usize>,
}

impl DotDimensionNumbers {
    pub fn new(
        lhs_contract: Vec<usize>,
        rhs_contract: Vec<usize>,
        lhs_batch: Vec<usize>,
        rhs_batch: Vec<usize>,
    ) -> Self {
        Self {
            lhs_contract,
            rhs_contract,
            lhs_batch,
            rhs_batch,
        }
    }
}

fn dot_general_shape(
    lhs_shape: &[usize],
    rhs_shape: &[usize],
    dn: &DotDimensionNumbers,
) -> Result<
    (
        Vec<usize>,
        Vec<usize>,
        Vec<usize>,
        Vec<usize>,
        Vec<usize>,
        Vec<usize>,
    ),
    SourceError,
> {
    if dn.lhs_contract.len() != dn.rhs_contract.len() || dn.lhs_batch.len() != dn.rhs_batch.len() {
        return Err(SourceError::new(
            SourceErrorClass::ValueError,
            "dot_general dimension_numbers length mismatch",
        ));
    }
    for (&lc, &rc) in dn.lhs_contract.iter().zip(dn.rhs_contract.iter()) {
        if lc >= lhs_shape.len() || rc >= rhs_shape.len() || lhs_shape[lc] != rhs_shape[rc] {
            return Err(SourceError::new(
                SourceErrorClass::TypeError,
                format!(
                    "dot_general contracting dimension mismatch: {lhs_shape:?} vs {rhs_shape:?}"
                ),
            ));
        }
    }
    for (&lb, &rb) in dn.lhs_batch.iter().zip(dn.rhs_batch.iter()) {
        if lb >= lhs_shape.len() || rb >= rhs_shape.len() || lhs_shape[lb] != rhs_shape[rb] {
            return Err(SourceError::new(
                SourceErrorClass::TypeError,
                format!("dot_general batch dimension mismatch: {lhs_shape:?} vs {rhs_shape:?}"),
            ));
        }
    }
    let lhs_free: Vec<usize> = (0..lhs_shape.len())
        .filter(|i| !dn.lhs_contract.contains(i) && !dn.lhs_batch.contains(i))
        .collect();
    let rhs_free: Vec<usize> = (0..rhs_shape.len())
        .filter(|i| !dn.rhs_contract.contains(i) && !dn.rhs_batch.contains(i))
        .collect();
    let batch_dims: Vec<usize> = dn.lhs_batch.iter().map(|&i| lhs_shape[i]).collect();
    let lhs_free_dims: Vec<usize> = lhs_free.iter().map(|&i| lhs_shape[i]).collect();
    let rhs_free_dims: Vec<usize> = rhs_free.iter().map(|&i| rhs_shape[i]).collect();
    let mut out_shape =
        Vec::with_capacity(batch_dims.len() + lhs_free_dims.len() + rhs_free_dims.len());
    out_shape.extend(&batch_dims);
    out_shape.extend(&lhs_free_dims);
    out_shape.extend(&rhs_free_dims);
    Ok((
        out_shape,
        lhs_free,
        rhs_free,
        batch_dims,
        lhs_free_dims,
        rhs_free_dims,
    ))
}

fn eval_dot_general_host(
    lhs: &Array,
    rhs: &Array,
    dn: &DotDimensionNumbers,
) -> Result<Array, SourceError> {
    use super::super::array::row_major_strides;
    lhs.check_live()?;
    rhs.check_live()?;
    if lhs.dtype() != rhs.dtype() {
        return Err(SourceError::new(
            SourceErrorClass::TypeError,
            format!(
                "dot_general requires matching dtypes, got {:?} and {:?}",
                lhs.dtype(),
                rhs.dtype()
            ),
        ));
    }
    let (out_shape, lhs_free, rhs_free, _bdims, lhs_fdims, rhs_fdims) =
        dot_general_shape(lhs.shape(), rhs.shape(), dn)?;
    let b_cnt: usize = dn.lhs_batch.iter().map(|&i| lhs.shape()[i]).product();
    let k_cnt: usize = dn.lhs_contract.iter().map(|&i| lhs.shape()[i]).product();
    let m_cnt: usize = lhs_fdims.iter().product();
    let n_cnt: usize = rhs_fdims.iter().product();

    let mut l_perm = Vec::with_capacity(lhs.ndim());
    l_perm.extend(&dn.lhs_batch);
    l_perm.extend(&lhs_free);
    l_perm.extend(&dn.lhs_contract);
    let l_ord = lhs.transpose_host(&l_perm)?;

    let mut r_perm = Vec::with_capacity(rhs.ndim());
    r_perm.extend(&dn.rhs_batch);
    r_perm.extend(&dn.rhs_contract);
    r_perm.extend(&rhs_free);
    let r_ord = rhs.transpose_host(&r_perm)?;

    let _ = row_major_strides(&out_shape);
    let weak = lhs.weak_type() && rhs.weak_type();
    let data = if lhs.dtype().kind() == DTypeKind::ComplexFloating {
        let la = l_ord.data().to_c128_vec();
        let rb = r_ord.data().to_c128_vec();
        let mut out = vec![[0.0_f64, 0.0_f64]; b_cnt * m_cnt * n_cnt];
        for b in 0..b_cnt {
            for m in 0..m_cnt {
                for n in 0..n_cnt {
                    let mut sum = [0.0_f64, 0.0_f64];
                    for k in 0..k_cnt {
                        let a = la[(b * m_cnt + m) * k_cnt + k];
                        let bv = rb[(b * k_cnt + k) * n_cnt + n];
                        sum = c_add(sum, c_mul(a, bv));
                    }
                    out[(b * m_cnt + m) * n_cnt + n] = sum;
                }
            }
        }
        ArrayData::from_c128_vec(&out, lhs.dtype())?
    } else if matches!(
        lhs.dtype().kind(),
        DTypeKind::SignedInteger | DTypeKind::UnsignedInteger
    ) {
        let la = l_ord.data().to_i64_vec();
        let rb = r_ord.data().to_i64_vec();
        let mut out = vec![0_i64; b_cnt * m_cnt * n_cnt];
        for b in 0..b_cnt {
            for m in 0..m_cnt {
                for n in 0..n_cnt {
                    let mut sum = 0_i64;
                    for k in 0..k_cnt {
                        sum = sum.wrapping_add(
                            la[(b * m_cnt + m) * k_cnt + k]
                                .wrapping_mul(rb[(b * k_cnt + k) * n_cnt + n]),
                        );
                    }
                    out[(b * m_cnt + m) * n_cnt + n] = sum;
                }
            }
        }
        ArrayData::from_i64_vec(&out, lhs.dtype())?
    } else {
        let la = l_ord.data().to_f64_vec();
        let rb = r_ord.data().to_f64_vec();
        let mut out = vec![0.0_f64; b_cnt * m_cnt * n_cnt];
        for b in 0..b_cnt {
            for m in 0..m_cnt {
                for n in 0..n_cnt {
                    let mut sum = 0.0_f64;
                    for k in 0..k_cnt {
                        sum += la[(b * m_cnt + m) * k_cnt + k] * rb[(b * k_cnt + k) * n_cnt + n];
                    }
                    out[(b * m_cnt + m) * n_cnt + n] = sum;
                }
            }
        }
        ArrayData::from_f64_vec(&out, lhs.dtype())?
    };
    Array::from_data(out_shape, lhs.dtype(), weak, data)
}

fn unbox_pad_cfg(params: &JaxprParams) -> Result<Vec<(isize, isize, isize)>, CoreIrError> {
    let g = params.read().expect("params lock poisoned");
    g.get("padding_config")
        .and_then(|v| v.downcast_ref::<Vec<(isize, isize, isize)>>().cloned())
        .ok_or_else(|| {
            CoreIrError::Source(SourceError::new(
                SourceErrorClass::KeyError,
                "missing padding_config param",
            ))
        })
}

fn unbox_dot_dn(params: &JaxprParams) -> Result<DotDimensionNumbers, CoreIrError> {
    let g = params.read().expect("params lock poisoned");
    g.get("dimension_numbers")
        .and_then(|v| v.downcast_ref::<DotDimensionNumbers>().cloned())
        .ok_or_else(|| {
            CoreIrError::Source(SourceError::new(
                SourceErrorClass::KeyError,
                "missing dimension_numbers param",
            ))
        })
}

struct LaxOpsPrims {
    reduce_prod: Primitive,
    reduce_max: Primitive,
    reduce_min: Primitive,
    reduce_and: Primitive,
    reduce_or: Primitive,
    argmax: Primitive,
    argmin: Primitive,
    cumsum: Primitive,
    cumprod: Primitive,
    cummax: Primitive,
    cummin: Primitive,
    sort: Primitive,
    dot_general: Primitive,
    pad: Primitive,
}

fn build_reduce_prim(name: &'static str, op: ReduceOp) -> Primitive {
    let p = Primitive::new(name);
    p.def_impl(Arc::new(move |args, params| {
        let x = core_to_array(&args[0])?;
        let axes = unbox_usize_vec_param(params, "axes")?;
        reduce_with_op(&x, &axes, op)
            .map(array_val)
            .map_err(CoreIrError::Source)
    }));
    p.def_abstract_eval(Arc::new(|args, params| {
        let avals = extract_avals(args)?;
        let axes = unbox_usize_vec_param(params, "axes")?;
        let out_shape = reduce_out_shape(avals[0].shape(), &axes)?;
        Ok(shaped_out(ShapedArray::new(
            out_shape,
            avals[0].dtype(),
            avals[0].weak_type(),
        )))
    }));
    let p_b = p.clone();
    register_fancy_batcher(
        &p,
        Arc::new(move |parent, axis_data, args, dims, params, prov| {
            let d0 = &dims[0];
            let pref = PrimitiveRef::from(&p_b);
            if d0.is_not_mapped() {
                let o = bind_batch_primitive_with_parent(parent, &pref, args, params, prov)?;
                return Ok((o, vec![BatchDim::NotMapped]));
            }
            let axes = unbox_usize_vec_param(params, "axes")?;
            let x = bdim_at_front(parent, Arc::clone(&args[0]), d0, axis_data.size, None, prov)?;
            let shifted: Vec<usize> = axes.into_iter().map(|a| a + 1).collect();
            let bp = make_params(vec![("axes", Arc::new(shifted))]);
            let o = bind_batch_primitive_with_parent(parent, &pref, &[x], &bp, prov)?;
            Ok((o, vec![BatchDim::Axis(0)]))
        }),
    );
    p
}

fn build_cum_prim(name: &'static str, kind: CumKind) -> Primitive {
    let p = Primitive::new(name);
    p.def_impl(Arc::new(move |args, params| {
        let x = core_to_array(&args[0])?;
        let axis = unbox_usize_param(params, "axis")?;
        let reverse = unbox_bool_param(params, "reverse")?;
        cum_with_op(&x, axis, reverse, kind)
            .map(array_val)
            .map_err(CoreIrError::Source)
    }));
    p.def_abstract_eval(unary_abs_eval(UnaryOutDtype::Same));
    let p_b = p.clone();
    register_fancy_batcher(
        &p,
        Arc::new(move |parent, axis_data, args, dims, params, prov| {
            let d0 = &dims[0];
            let pref = PrimitiveRef::from(&p_b);
            if d0.is_not_mapped() {
                let o = bind_batch_primitive_with_parent(parent, &pref, args, params, prov)?;
                return Ok((o, vec![BatchDim::NotMapped]));
            }
            let ax = unbox_usize_param(params, "axis")?;
            let rev_f = unbox_bool_param(params, "reverse")?;
            let x = bdim_at_front(parent, Arc::clone(&args[0]), d0, axis_data.size, None, prov)?;
            let bp = make_params(vec![
                ("axis", Arc::new(ax + 1)),
                ("reverse", Arc::new(rev_f)),
            ]);
            let o = bind_batch_primitive_with_parent(parent, &pref, &[x], &bp, prov)?;
            Ok((o, vec![BatchDim::Axis(0)]))
        }),
    );
    p
}

fn build_arg_extrema_prim(name: &'static str, is_max: bool) -> Primitive {
    let p = Primitive::new(name);
    p.def_impl(Arc::new(move |args, params| {
        let x = core_to_array(&args[0])?;
        let axes = unbox_usize_vec_param(params, "axes")?;
        let idx_dtype = unbox_dtype_param(params, "index_dtype")?;
        arg_extrema_host(&x, axes[0], is_max, idx_dtype)
            .map(array_val)
            .map_err(CoreIrError::Source)
    }));
    p.def_abstract_eval(Arc::new(|args, params| {
        let avals = extract_avals(args)?;
        let axes = unbox_usize_vec_param(params, "axes")?;
        let idx_dtype = unbox_dtype_param(params, "index_dtype")?;
        let out_shape = reduce_out_shape(avals[0].shape(), &axes)?;
        Ok(shaped_out(ShapedArray::new(out_shape, idx_dtype, false)))
    }));
    let p_b = p.clone();
    register_fancy_batcher(
        &p,
        Arc::new(move |parent, axis_data, args, dims, params, prov| {
            let d0 = &dims[0];
            let pref = PrimitiveRef::from(&p_b);
            if d0.is_not_mapped() {
                let o = bind_batch_primitive_with_parent(parent, &pref, args, params, prov)?;
                return Ok((o, vec![BatchDim::NotMapped]));
            }
            let axes = unbox_usize_vec_param(params, "axes")?;
            let idx_dtype = unbox_dtype_param(params, "index_dtype")?;
            let x = bdim_at_front(parent, Arc::clone(&args[0]), d0, axis_data.size, None, prov)?;
            let bp = make_params(vec![
                ("axes", Arc::new(vec![axes[0] + 1])),
                ("index_dtype", Arc::new(idx_dtype)),
            ]);
            let o = bind_batch_primitive_with_parent(parent, &pref, &[x], &bp, prov)?;
            Ok((o, vec![BatchDim::Axis(0)]))
        }),
    );
    reg_zero_jvp(&p, 1);
    p
}

static LAX_OPS_PRIMS: LazyLock<LaxOpsPrims> = LazyLock::new(|| {
    let reduce_prod = build_reduce_prim("reduce_prod", ReduceOp::Prod);
    let reduce_max = build_reduce_prim("reduce_max", ReduceOp::Max);
    let reduce_min = build_reduce_prim("reduce_min", ReduceOp::Min);
    let reduce_and = build_reduce_prim("reduce_and", ReduceOp::And);
    let reduce_or = build_reduce_prim("reduce_or", ReduceOp::Or);
    let argmax = build_arg_extrema_prim("argmax", true);
    let argmin = build_arg_extrema_prim("argmin", false);
    let cumsum = build_cum_prim("cumsum", CumKind::Sum);
    let cumprod = build_cum_prim("cumprod", CumKind::Prod);
    let cummax = build_cum_prim("cummax", CumKind::Max);
    let cummin = build_cum_prim("cummin", CumKind::Min);

    for p_z in [&reduce_and, &reduce_or] {
        reg_zero_jvp(p_z, 1);
    }

    // reduce_prod JVP: sum((val_out_bcast * dx) / x, axes)
    {
        let rprod_c = reduce_prod.clone();
        register_jvp(
            &reduce_prod,
            Arc::new(move |parent, primals, tangents, params, prov| {
                let val_out = lax_bind_with_parent(parent, &rprod_c, primals, params, prov)?;
                if is_zero(&tangents[0]) {
                    let z = p2tz_core(&val_out, prov)?;
                    return Ok((val_out, z));
                }
                let x = &primals[0];
                let x_av = ad_aval_shaped(x, prov)?;
                let axes = unbox_usize_vec_param(params, "axes")?;
                let keep: Vec<usize> = (0..x_av.ndim()).filter(|i| !axes.contains(i)).collect();
                let bp = make_params(vec![
                    ("shape", Arc::new(x_av.shape().to_vec())),
                    ("broadcast_dimensions", Arc::new(keep)),
                ]);
                let b_val = lax_bind_with_parent(
                    parent,
                    broadcast_in_dim_p(),
                    &[Arc::clone(&val_out)],
                    &bp,
                    prov,
                )?;
                let quot = lax_bind_with_parent(
                    parent,
                    div_p(),
                    &[Arc::clone(&tangents[0]), Arc::clone(x)],
                    &empty_params(),
                    prov,
                )?;
                let prod =
                    lax_bind_with_parent(parent, mul_p(), &[b_val, quot], &empty_params(), prov)?;
                let t_out = lax_bind_with_parent(parent, reduce_sum_p(), &[prod], params, prov)?;
                Ok((val_out, t_out))
            }),
        );
    }

    // reduce_max / reduce_min JVP using indicator mask
    for rmax_prim in [&reduce_max, &reduce_min] {
        let p_c = rmax_prim.clone();
        register_jvp(
            rmax_prim,
            Arc::new(move |parent, primals, tangents, params, prov| {
                let val_out = lax_bind_with_parent(parent, &p_c, primals, params, prov)?;
                if is_zero(&tangents[0]) {
                    let z = p2tz_core(&val_out, prov)?;
                    return Ok((val_out, z));
                }
                let x = &primals[0];
                let x_av = ad_aval_shaped(x, prov)?;
                let axes = unbox_usize_vec_param(params, "axes")?;
                let keep: Vec<usize> = (0..x_av.ndim()).filter(|i| !axes.contains(i)).collect();
                let bp = make_params(vec![
                    ("shape", Arc::new(x_av.shape().to_vec())),
                    ("broadcast_dimensions", Arc::new(keep)),
                ]);
                let b_val = lax_bind_with_parent(
                    parent,
                    broadcast_in_dim_p(),
                    &[Arc::clone(&val_out)],
                    &bp,
                    prov,
                )?;
                let mask = lax_bind_with_parent(
                    parent,
                    eq_p(),
                    &[Arc::clone(x), b_val],
                    &empty_params(),
                    prov,
                )?;
                let z = zeros_like_val(&tangents[0], prov)?;
                let masked = lax_bind_with_parent(
                    parent,
                    select_n_p(),
                    &[mask, z, Arc::clone(&tangents[0])],
                    &empty_params(),
                    prov,
                )?;
                let t_out = lax_bind_with_parent(parent, reduce_sum_p(), &[masked], params, prov)?;
                Ok((val_out, t_out))
            }),
        );
    }

    // cumsum AD (JVP + linear transpose with flipped reverse)
    {
        let csum_j = cumsum.clone();
        defjvp(
            &cumsum,
            vec![Some(Arc::new(move |parent, dx, _primals, params, prov| {
                lax_bind_with_parent(parent, &csum_j, &[dx], params, prov)
            }))],
        );
        let csum_t = cumsum.clone();
        deflinear2(
            &cumsum,
            Arc::new(move |ct, _args, params, prov| {
                let p = ad::detect_innermost_trace(std::slice::from_ref(&ct));
                let ax = unbox_usize_param(params, "axis")?;
                let rev_f = unbox_bool_param(params, "reverse")?;
                let tp = make_params(vec![("axis", Arc::new(ax)), ("reverse", Arc::new(!rev_f))]);
                Ok(vec![Some(lax_bind_with_parent(
                    p.as_ref(),
                    &csum_t,
                    &[ct],
                    &tp,
                    prov,
                )?)])
            }),
        );
    }

    // sort
    let sort = Primitive::new("sort");
    sort.def_impl(Arc::new(|args, params| {
        let x = core_to_array(&args[0])?;
        let dim = unbox_usize_param(params, "dimension")?;
        sort_axis_host(&x, dim)
            .map(array_val)
            .map_err(CoreIrError::Source)
    }));
    sort.def_abstract_eval(unary_abs_eval(UnaryOutDtype::Same));
    {
        let sort_b = sort.clone();
        register_fancy_batcher(
            &sort,
            Arc::new(move |parent, axis_data, args, dims, params, prov| {
                let d0 = &dims[0];
                let pref = PrimitiveRef::from(&sort_b);
                if d0.is_not_mapped() {
                    let o = bind_batch_primitive_with_parent(parent, &pref, args, params, prov)?;
                    return Ok((o, vec![BatchDim::NotMapped]));
                }
                let dim = unbox_usize_param(params, "dimension")?;
                let x =
                    bdim_at_front(parent, Arc::clone(&args[0]), d0, axis_data.size, None, prov)?;
                let bp = make_params(vec![("dimension", Arc::new(dim + 1))]);
                let o = bind_batch_primitive_with_parent(parent, &pref, &[x], &bp, prov)?;
                Ok((o, vec![BatchDim::Axis(0)]))
            }),
        );
        reg_zero_jvp(&sort, 1);
    }

    // dot_general
    let dot_general = Primitive::new("dot_general");
    dot_general.def_impl(Arc::new(|args, params| {
        let lhs = core_to_array(&args[0])?;
        let rhs = core_to_array(&args[1])?;
        let dn = unbox_dot_dn(params)?;
        eval_dot_general_host(&lhs, &rhs, &dn)
            .map(array_val)
            .map_err(CoreIrError::Source)
    }));
    dot_general.def_abstract_eval(Arc::new(|args, params| {
        let avals = extract_avals(args)?;
        check_same_dtypes("dot_general", &[&avals[0], &avals[1]]).map_err(CoreIrError::Source)?;
        let dn = unbox_dot_dn(params)?;
        let (out_shape, _, _, _, _, _) = dot_general_shape(avals[0].shape(), avals[1].shape(), &dn)
            .map_err(CoreIrError::Source)?;
        let weak = avals[0].weak_type() && avals[1].weak_type();
        Ok(shaped_out(ShapedArray::new(
            out_shape,
            avals[0].dtype(),
            weak,
        )))
    }));
    {
        let dg_l = dot_general.clone();
        let dg_r = dot_general.clone();
        defbilinear(
            &dot_general,
            Arc::new(move |ct, x, y, params, prov| {
                // lhs cotangent from ct [B..., M..., N...] and rhs
                let dn = unbox_dot_dn(params)?;
                let x_av = ad_aval_shaped(x, prov)?;
                let y_av = ad_aval_shaped(y, prov)?;
                let (_, lhs_free, rhs_free, _, _, _) =
                    dot_general_shape(x_av.shape(), y_av.shape(), &dn)
                        .map_err(CoreIrError::Source)?;
                let b_len = dn.lhs_batch.len();
                let m_len = lhs_free.len();
                let n_len = rhs_free.len();
                let ct_batch: Vec<usize> = (0..b_len).collect();
                let ct_contract: Vec<usize> = ((b_len + m_len)..(b_len + m_len + n_len)).collect();
                let t_dn =
                    DotDimensionNumbers::new(ct_contract, rhs_free, ct_batch, dn.rhs_batch.clone());
                let p = ad::detect_innermost_trace(&[Arc::clone(&ct), Arc::clone(y)]);
                let raw = lax_bind_with_parent(
                    p.as_ref(),
                    &dg_l,
                    &[ct, Arc::clone(y)],
                    &make_params(vec![("dimension_numbers", Arc::new(t_dn))]),
                    prov,
                )?;
                // raw axes: [B..., M..., K...]; permute back to lhs axis order
                let mut cur_axes = Vec::with_capacity(x_av.ndim());
                cur_axes.extend(&dn.lhs_batch);
                cur_axes.extend(&lhs_free);
                cur_axes.extend(&dn.lhs_contract);
                let mut inv = vec![0usize; x_av.ndim()];
                for (cur_pos, &orig_ax) in cur_axes.iter().enumerate() {
                    inv[orig_ax] = cur_pos;
                }
                if inv.iter().enumerate().all(|(i, &p)| i == p) {
                    Ok(raw)
                } else {
                    lax_bind_with_parent(
                        p.as_ref(),
                        transpose_p(),
                        &[raw],
                        &make_params(vec![("permutation", Arc::new(inv))]),
                        prov,
                    )
                }
            }),
            Arc::new(move |ct, x, y, params, prov| {
                // rhs cotangent from lhs and ct [B..., M..., N...]
                let dn = unbox_dot_dn(params)?;
                let x_av = ad_aval_shaped(x, prov)?;
                let y_av = ad_aval_shaped(y, prov)?;
                let (_, lhs_free, rhs_free, _, _, _) =
                    dot_general_shape(x_av.shape(), y_av.shape(), &dn)
                        .map_err(CoreIrError::Source)?;
                let b_len = dn.lhs_batch.len();
                let m_len = lhs_free.len();
                let ct_batch: Vec<usize> = (0..b_len).collect();
                let ct_contract: Vec<usize> = (b_len..(b_len + m_len)).collect();
                let t_dn =
                    DotDimensionNumbers::new(lhs_free, ct_contract, dn.lhs_batch.clone(), ct_batch);
                let p = ad::detect_innermost_trace(&[Arc::clone(x), Arc::clone(&ct)]);
                let raw = lax_bind_with_parent(
                    p.as_ref(),
                    &dg_r,
                    &[Arc::clone(x), ct],
                    &make_params(vec![("dimension_numbers", Arc::new(t_dn))]),
                    prov,
                )?;
                // raw axes: [B..., K..., N...]; permute back to rhs axis order
                let mut cur_axes = Vec::with_capacity(y_av.ndim());
                cur_axes.extend(&dn.rhs_batch);
                cur_axes.extend(&dn.rhs_contract);
                cur_axes.extend(&rhs_free);
                let mut inv = vec![0usize; y_av.ndim()];
                for (cur_pos, &orig_ax) in cur_axes.iter().enumerate() {
                    inv[orig_ax] = cur_pos;
                }
                if inv.iter().enumerate().all(|(i, &p)| i == p) {
                    Ok(raw)
                } else {
                    lax_bind_with_parent(
                        p.as_ref(),
                        transpose_p(),
                        &[raw],
                        &make_params(vec![("permutation", Arc::new(inv))]),
                        prov,
                    )
                }
            }),
        );
        let dg_b = dot_general.clone();
        register_fancy_batcher(
            &dot_general,
            Arc::new(move |parent, axis_data, args, dims, params, prov| {
                let pref = PrimitiveRef::from(&dg_b);
                let dn = unbox_dot_dn(params)?;
                let (d0, d1) = (&dims[0], &dims[1]);
                if d0.is_not_mapped() && d1.is_not_mapped() {
                    let o = bind_batch_primitive_with_parent(parent, &pref, args, params, prov)?;
                    return Ok((o, vec![BatchDim::NotMapped]));
                }
                match (d0.as_axis(), d1.as_axis()) {
                    (Some(_), Some(_)) => {
                        let lhs = bdim_at_front(
                            parent,
                            Arc::clone(&args[0]),
                            d0,
                            axis_data.size,
                            None,
                            prov,
                        )?;
                        let rhs = bdim_at_front(
                            parent,
                            Arc::clone(&args[1]),
                            d1,
                            axis_data.size,
                            None,
                            prov,
                        )?;
                        let mut lhs_b = vec![0usize];
                        lhs_b.extend(dn.lhs_batch.iter().map(|i| i + 1));
                        let mut rhs_b = vec![0usize];
                        rhs_b.extend(dn.rhs_batch.iter().map(|i| i + 1));
                        let new_dn = DotDimensionNumbers::new(
                            dn.lhs_contract.iter().map(|i| i + 1).collect(),
                            dn.rhs_contract.iter().map(|i| i + 1).collect(),
                            lhs_b,
                            rhs_b,
                        );
                        let bp = make_params(vec![("dimension_numbers", Arc::new(new_dn))]);
                        let o = bind_batch_primitive_with_parent(
                            parent,
                            &pref,
                            &[lhs, rhs],
                            &bp,
                            prov,
                        )?;
                        Ok((o, vec![BatchDim::Axis(0)]))
                    }
                    (Some(_), None) => {
                        // LHS mapped at axis 0 -> batch dim of output is position b_len_orig
                        let lhs = bdim_at_front(
                            parent,
                            Arc::clone(&args[0]),
                            d0,
                            axis_data.size,
                            None,
                            prov,
                        )?;
                        let new_dn = DotDimensionNumbers::new(
                            dn.lhs_contract.iter().map(|i| i + 1).collect(),
                            dn.rhs_contract,
                            dn.lhs_batch.iter().map(|i| i + 1).collect(),
                            dn.rhs_batch,
                        );
                        let out_bdim = dn.lhs_batch.len();
                        let bp = make_params(vec![("dimension_numbers", Arc::new(new_dn))]);
                        let o = bind_batch_primitive_with_parent(
                            parent,
                            &pref,
                            &[lhs, Arc::clone(&args[1])],
                            &bp,
                            prov,
                        )?;
                        Ok((o, vec![BatchDim::Axis(out_bdim)]))
                    }
                    (None, Some(_)) => {
                        let rhs = bdim_at_front(
                            parent,
                            Arc::clone(&args[1]),
                            d1,
                            axis_data.size,
                            None,
                            prov,
                        )?;
                        let lhs_free_cnt = args[0].downcast_ref::<CoreIrValue>().map_or_else(
                            || {
                                super::super::interpreters::batching::shape_batch_core(
                                    prov, &args[0],
                                )
                                .unwrap()
                                .len()
                                    - dn.lhs_batch.len()
                                    - dn.lhs_contract.len()
                            },
                            |_| 0,
                        );
                        let out_bdim = dn.lhs_batch.len() + lhs_free_cnt;
                        let new_dn = DotDimensionNumbers::new(
                            dn.lhs_contract,
                            dn.rhs_contract.iter().map(|i| i + 1).collect(),
                            dn.lhs_batch,
                            dn.rhs_batch.iter().map(|i| i + 1).collect(),
                        );
                        let bp = make_params(vec![("dimension_numbers", Arc::new(new_dn))]);
                        let o = bind_batch_primitive_with_parent(
                            parent,
                            &pref,
                            &[Arc::clone(&args[0]), rhs],
                            &bp,
                            prov,
                        )?;
                        Ok((o, vec![BatchDim::Axis(out_bdim)]))
                    }
                    (None, None) => unreachable!(),
                }
            }),
        );
    }

    // pad
    let pad = Primitive::new("pad");
    pad.def_impl(Arc::new(|args, params| {
        let op = core_to_array(&args[0])?;
        let pv = core_to_array(&args[1])?;
        let cfg = unbox_pad_cfg(params)?;
        op.pad_host(&pv, &cfg)
            .map(array_val)
            .map_err(CoreIrError::Source)
    }));
    pad.def_abstract_eval(Arc::new(|args, params| {
        let avals = extract_avals(args)?;
        check_same_dtypes("pad", &[&avals[0], &avals[1]]).map_err(CoreIrError::Source)?;
        let cfg = unbox_pad_cfg(params)?;
        let mut out_shape = Vec::with_capacity(avals[0].ndim());
        for (ax, &(low, high, interior)) in cfg.iter().enumerate() {
            let dim = avals[0].shape()[ax] as isize;
            let interior_tot = if dim <= 1 { 0 } else { (dim - 1) * interior };
            out_shape.push((dim + low + high + interior_tot) as usize);
        }
        Ok(shaped_out(ShapedArray::new(
            out_shape,
            avals[0].dtype(),
            avals[0].weak_type() && avals[1].weak_type(),
        )))
    }));
    {
        deflinear2(
            &pad,
            Arc::new(|ct, args, params, prov| {
                let p = ad::detect_innermost_trace(std::slice::from_ref(&ct));
                let cfg = unbox_pad_cfg(params)?;
                let op_av = ad_aval_shaped(&args[0], prov)?;
                let ct_av = ad_aval_shaped(&ct, prov)?;
                let starts: Vec<usize> = cfg.iter().map(|&(l, _, _)| l.max(0) as usize).collect();
                let strides: Vec<usize> = cfg.iter().map(|&(_, _, i)| (i + 1) as usize).collect();
                let limits: Vec<usize> = starts
                    .iter()
                    .zip(op_av.shape().iter())
                    .zip(strides.iter())
                    .zip(ct_av.shape().iter())
                    .map(|(((&st, &d), &sp), &cd)| {
                        let end = st + d * sp;
                        if d == 0 { st } else { (end - sp + 1).min(cd) }
                    })
                    .collect();
                let sp = make_params(vec![
                    ("start_indices", Arc::new(starts)),
                    ("limit_indices", Arc::new(limits)),
                    ("strides", Arc::new(strides)),
                ]);
                let op_ct =
                    lax_bind_with_parent(p.as_ref(), slice_p(), &[Arc::clone(&ct)], &sp, prov)?;
                let ca = if is_undefined_primal(&args[0]) {
                    Some(Arc::clone(&op_ct))
                } else {
                    None
                };
                let cb = if is_undefined_primal(&args[1]) {
                    let all_ct_axes: Vec<usize> = (0..ct_av.ndim()).collect();
                    let total = if all_ct_axes.is_empty() {
                        ct
                    } else {
                        lax_bind_with_parent(
                            p.as_ref(),
                            reduce_sum_p(),
                            &[ct],
                            &make_params(vec![("axes", Arc::new(all_ct_axes))]),
                            prov,
                        )?
                    };
                    let inner_axes: Vec<usize> = (0..op_av.ndim()).collect();
                    let inner_sum = if inner_axes.is_empty() {
                        op_ct
                    } else {
                        lax_bind_with_parent(
                            p.as_ref(),
                            reduce_sum_p(),
                            &[op_ct],
                            &make_params(vec![("axes", Arc::new(inner_axes))]),
                            prov,
                        )?
                    };
                    Some(lax_bind_with_parent(
                        p.as_ref(),
                        sub_p(),
                        &[total, inner_sum],
                        &empty_params(),
                        prov,
                    )?)
                } else {
                    None
                };
                Ok(vec![ca, cb])
            }),
        );
        let pad_b = pad.clone();
        register_fancy_batcher(
            &pad,
            Arc::new(move |parent, axis_data, args, dims, params, prov| {
                let pref = PrimitiveRef::from(&pad_b);
                if dims.iter().all(BatchDim::is_not_mapped) {
                    let o = bind_batch_primitive_with_parent(parent, &pref, args, params, prov)?;
                    return Ok((o, vec![BatchDim::NotMapped]));
                }
                let cfg = unbox_pad_cfg(params)?;
                let op = bdim_at_front(
                    parent,
                    Arc::clone(&args[0]),
                    &dims[0],
                    axis_data.size,
                    None,
                    prov,
                )?;
                let mut new_cfg = vec![(0isize, 0isize, 0isize)];
                new_cfg.extend(cfg);
                let bp = make_params(vec![("padding_config", Arc::new(new_cfg))]);
                let o = bind_batch_primitive_with_parent(
                    parent,
                    &pref,
                    &[op, Arc::clone(&args[1])],
                    &bp,
                    prov,
                )?;
                Ok((o, vec![BatchDim::Axis(0)]))
            }),
        );
    }

    LaxOpsPrims {
        reduce_prod,
        reduce_max,
        reduce_min,
        reduce_and,
        reduce_or,
        argmax,
        argmin,
        cumsum,
        cumprod,
        cummax,
        cummin,
        sort,
        dot_general,
        pad,
    }
});

pub fn reduce_prod_p() -> &'static Primitive {
    &LAX_OPS_PRIMS.reduce_prod
}
pub fn reduce_max_p() -> &'static Primitive {
    &LAX_OPS_PRIMS.reduce_max
}
pub fn reduce_min_p() -> &'static Primitive {
    &LAX_OPS_PRIMS.reduce_min
}
pub fn reduce_and_p() -> &'static Primitive {
    &LAX_OPS_PRIMS.reduce_and
}
pub fn reduce_or_p() -> &'static Primitive {
    &LAX_OPS_PRIMS.reduce_or
}
pub fn argmax_p() -> &'static Primitive {
    &LAX_OPS_PRIMS.argmax
}
pub fn argmin_p() -> &'static Primitive {
    &LAX_OPS_PRIMS.argmin
}
pub fn cumsum_p() -> &'static Primitive {
    &LAX_OPS_PRIMS.cumsum
}
pub fn cumprod_p() -> &'static Primitive {
    &LAX_OPS_PRIMS.cumprod
}
pub fn cummax_p() -> &'static Primitive {
    &LAX_OPS_PRIMS.cummax
}
pub fn cummin_p() -> &'static Primitive {
    &LAX_OPS_PRIMS.cummin
}
pub fn sort_p() -> &'static Primitive {
    &LAX_OPS_PRIMS.sort
}
pub fn dot_general_p() -> &'static Primitive {
    &LAX_OPS_PRIMS.dot_general
}
pub fn pad_p() -> &'static Primitive {
    &LAX_OPS_PRIMS.pad
}

fn normalize_axes_for_op(
    operand: &CoreIrValue,
    axes: &[isize],
    name: &str,
) -> Result<Vec<usize>, SourceError> {
    let prov = super::super::array::default_array_provider();
    let aval = ad::typeof_core(prov.as_ref(), operand)
        .map_err(|e| SourceError::new(SourceErrorClass::RuntimeError, e.to_string()))?;
    let shaped = aval.downcast_ref::<ShapedArray>().ok_or_else(|| {
        SourceError::new(
            SourceErrorClass::TypeError,
            format!("expected ShapedArray in {name}"),
        )
    })?;
    let mut norm = Vec::with_capacity(axes.len());
    for &ax in axes {
        let u = canonicalize_axis(ax, shaped.ndim())?;
        if norm.contains(&u) {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                format!("duplicate axis {ax}"),
            ));
        }
        norm.push(u);
    }
    norm.sort_unstable();
    Ok(norm)
}

pub fn reduce_prod(operand: &CoreIrValue, axes: &[isize]) -> Result<CoreIrValue, SourceError> {
    let norm = normalize_axes_for_op(operand, axes, "reduce_prod")?;
    lax_bind(
        reduce_prod_p(),
        &[Arc::clone(operand)],
        make_params(vec![("axes", Arc::new(norm))]),
    )
}
pub fn reduce_max(operand: &CoreIrValue, axes: &[isize]) -> Result<CoreIrValue, SourceError> {
    let norm = normalize_axes_for_op(operand, axes, "reduce_max")?;
    lax_bind(
        reduce_max_p(),
        &[Arc::clone(operand)],
        make_params(vec![("axes", Arc::new(norm))]),
    )
}
pub fn reduce_min(operand: &CoreIrValue, axes: &[isize]) -> Result<CoreIrValue, SourceError> {
    let norm = normalize_axes_for_op(operand, axes, "reduce_min")?;
    lax_bind(
        reduce_min_p(),
        &[Arc::clone(operand)],
        make_params(vec![("axes", Arc::new(norm))]),
    )
}
pub fn reduce_and(operand: &CoreIrValue, axes: &[isize]) -> Result<CoreIrValue, SourceError> {
    let norm = normalize_axes_for_op(operand, axes, "reduce_and")?;
    lax_bind(
        reduce_and_p(),
        &[Arc::clone(operand)],
        make_params(vec![("axes", Arc::new(norm))]),
    )
}
pub fn reduce_or(operand: &CoreIrValue, axes: &[isize]) -> Result<CoreIrValue, SourceError> {
    let norm = normalize_axes_for_op(operand, axes, "reduce_or")?;
    lax_bind(
        reduce_or_p(),
        &[Arc::clone(operand)],
        make_params(vec![("axes", Arc::new(norm))]),
    )
}

pub fn argmax(
    operand: &CoreIrValue,
    axis: isize,
    index_dtype: DType,
) -> Result<CoreIrValue, SourceError> {
    let norm = normalize_axes_for_op(operand, &[axis], "argmax")?;
    lax_bind(
        argmax_p(),
        &[Arc::clone(operand)],
        make_params(vec![
            ("axes", Arc::new(norm)),
            ("index_dtype", Arc::new(index_dtype)),
        ]),
    )
}
pub fn argmin(
    operand: &CoreIrValue,
    axis: isize,
    index_dtype: DType,
) -> Result<CoreIrValue, SourceError> {
    let norm = normalize_axes_for_op(operand, &[axis], "argmin")?;
    lax_bind(
        argmin_p(),
        &[Arc::clone(operand)],
        make_params(vec![
            ("axes", Arc::new(norm)),
            ("index_dtype", Arc::new(index_dtype)),
        ]),
    )
}

pub fn cumsum(
    operand: &CoreIrValue,
    axis: isize,
    reverse: bool,
) -> Result<CoreIrValue, SourceError> {
    let norm = normalize_axes_for_op(operand, &[axis], "cumsum")?;
    lax_bind(
        cumsum_p(),
        &[Arc::clone(operand)],
        make_params(vec![
            ("axis", Arc::new(norm[0])),
            ("reverse", Arc::new(reverse)),
        ]),
    )
}
pub fn cumprod(
    operand: &CoreIrValue,
    axis: isize,
    reverse: bool,
) -> Result<CoreIrValue, SourceError> {
    let norm = normalize_axes_for_op(operand, &[axis], "cumprod")?;
    lax_bind(
        cumprod_p(),
        &[Arc::clone(operand)],
        make_params(vec![
            ("axis", Arc::new(norm[0])),
            ("reverse", Arc::new(reverse)),
        ]),
    )
}
pub fn cummax(
    operand: &CoreIrValue,
    axis: isize,
    reverse: bool,
) -> Result<CoreIrValue, SourceError> {
    let norm = normalize_axes_for_op(operand, &[axis], "cummax")?;
    lax_bind(
        cummax_p(),
        &[Arc::clone(operand)],
        make_params(vec![
            ("axis", Arc::new(norm[0])),
            ("reverse", Arc::new(reverse)),
        ]),
    )
}
pub fn cummin(
    operand: &CoreIrValue,
    axis: isize,
    reverse: bool,
) -> Result<CoreIrValue, SourceError> {
    let norm = normalize_axes_for_op(operand, &[axis], "cummin")?;
    lax_bind(
        cummin_p(),
        &[Arc::clone(operand)],
        make_params(vec![
            ("axis", Arc::new(norm[0])),
            ("reverse", Arc::new(reverse)),
        ]),
    )
}

pub fn sort(operand: &CoreIrValue, dimension: isize) -> Result<CoreIrValue, SourceError> {
    let norm = normalize_axes_for_op(operand, &[dimension], "sort")?;
    lax_bind(
        sort_p(),
        &[Arc::clone(operand)],
        make_params(vec![("dimension", Arc::new(norm[0]))]),
    )
}

pub fn dot_general(
    lhs: &CoreIrValue,
    rhs: &CoreIrValue,
    dimension_numbers: DotDimensionNumbers,
) -> Result<CoreIrValue, SourceError> {
    lax_bind(
        dot_general_p(),
        &[Arc::clone(lhs), Arc::clone(rhs)],
        make_params(vec![("dimension_numbers", Arc::new(dimension_numbers))]),
    )
}

pub fn pad(
    operand: &CoreIrValue,
    padding_value: &CoreIrValue,
    padding_config: &[(isize, isize, isize)],
) -> Result<CoreIrValue, SourceError> {
    lax_bind(
        pad_p(),
        &[Arc::clone(operand), Arc::clone(padding_value)],
        make_params(vec![("padding_config", Arc::new(padding_config.to_vec()))]),
    )
}

pub(crate) fn lax_reduce_axis0(
    parent: Option<&CoreIrValue>,
    val: CoreIrValue,
    provider: &dyn AdProvider,
) -> Result<CoreIrValue, CoreIrError> {
    let params = make_params(vec![("axes", Arc::new(vec![0usize]))]);
    lax_bind_with_parent(parent, reduce_sum_p(), &[val], &params, provider)
}
