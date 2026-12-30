//! Port of `jax/_src/pallas/utils.py` (tiling arithmetic and lowering helpers).

use std::sync::Arc;

use crate::_src::core::{value_error, CoreIrError, SourceError, SourceErrorClass};
use crate::_src::ndarray_host::NdArrayValue;


fn zero_division_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ZeroDivisionError, message))
}

fn overflow_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::OverflowError, message))
}

/// Ceiling integer division `a / b` for non-negative `usize`.
pub fn cdiv(a: usize, b: usize) -> Result<usize, CoreIrError> {
    if b == 0 {
        return Err(zero_division_error("integer division or modulo by zero"));
    }
    Ok(a.div_ceil(b))
}

/// Exact signed ceiling division matching `jax._src.pallas.utils.cdiv`.
pub fn cdiv_signed(a: i64, b: i64) -> Result<i64, CoreIrError> {
    if b == 0 {
        return Err(zero_division_error("integer division or modulo by zero"));
    }
    let n = a as i128 + b as i128 - 1;
    if (n < 0) != (b < 0) {
        i64::try_from(-((-n).div_euclid(b as i128)))
    } else {
        i64::try_from(n.div_euclid(b as i128))
    }
    .map_err(|_| overflow_error("ceiling division result exceeds int64"))
}

/// Rounds `a` up to the nearest multiple of `alignment`.
pub fn align_to(a: i64, alignment: i64) -> Result<i64, CoreIrError> {
    let quotient = cdiv_signed(a, alignment)? as i128;
    i64::try_from(quotient * alignment as i128)
        .map_err(|_| overflow_error("aligned value exceeds int64"))
}

/// Computes row-major strides from `shape`.
pub fn strides_from_shape(shape: &[usize]) -> Vec<usize> {
    let mut size: usize = shape.iter().copied().product();
    let mut strides = Vec::with_capacity(shape.len());
    for &s in shape {
        size /= s;
        strides.push(size);
    }
    strides
}

/// Returns the smallest power of 2 greater than or equal to `n`.
pub fn next_power_of_2(n: usize) -> usize {
    if n <= 1 { 1 } else { n.next_power_of_two() }
}

/// Exact source `next_power_of_2(x: int)` raising `ValueError` for negative inputs.
pub fn next_power_of_2_checked(x: i64) -> Result<i64, CoreIrError> {
    if x < 0 {
        return Err(value_error(
            "`next_power_of_2` requires a non-negative integer.",
        ));
    }
    if x == 0 {
        Ok(1)
    } else {
        let shift = 64 - (x - 1).leading_zeros();
        if shift >= 63 {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::OverflowError,
                "`next_power_of_2` result does not fit in int64.",
            )));
        }
        Ok(1_i64 << shift)
    }
}

/// Source `_erf_inv_32_lowering_helper` (XLA CHLO constants).
pub fn erf_inv_32_lowering_helper(x: f32) -> f32 {
    const W_LT_5: [f32; 9] = [
        2.81022636e-08,
        3.43273939e-07,
        -3.5233877e-06,
        -4.39150654e-06,
        0.00021858087,
        -0.00125372503,
        -0.00417768164,
        0.246640727,
        1.50140941,
    ];
    const W_GT_5: [f32; 9] = [
        -0.000200214257,
        0.000100950558,
        0.00134934322,
        -0.00367342844,
        0.00573950773,
        -0.0076224613,
        0.00943887047,
        1.00167406,
        2.83297682,
    ];

    let mut w = -(x * -x).ln_1p();
    let w_lt_5 = w < 5.0;
    w = if w_lt_5 { w - 2.5 } else { w.sqrt() - 3.0 };

    let coeffs = if w_lt_5 { &W_LT_5 } else { &W_GT_5 };
    let mut p = coeffs[0];
    for &c in &coeffs[1..] {
        p = c + p * w;
    }
    if x.abs() == 1.0 { f32::INFINITY * x } else { p * x }
}

/// Source `_erf_inv_64_lowering_helper` (XLA CHLO constants).
pub fn erf_inv_64_lowering_helper(x: f64) -> f64 {
    const W_LT_625: [f64; 23] = [
        -3.6444120640178196996e-21,
        -1.685059138182016589e-19,
        1.2858480715256400167e-18,
        1.115787767802518096e-17,
        -1.333171662854620906e-16,
        2.0972767875968561637e-17,
        6.6376381343583238325e-15,
        -4.0545662729752068639e-14,
        -8.1519341976054721522e-14,
        2.6335093153082322977e-12,
        -1.2975133253453532498e-11,
        -5.4154120542946279317e-11,
        1.051212273321532285e-09,
        -4.1126339803469836976e-09,
        -2.9070369957882005086e-08,
        4.2347877827932403518e-07,
        -1.3654692000834678645e-06,
        -1.3882523362786468719e-05,
        0.0001867342080340571352,
        -0.00074070253416626697512,
        -0.0060336708714301490533,
        0.24015818242558961693,
        1.6536545626831027356,
    ];
    const W_LT_16: [f64; 19] = [
        2.2137376921775787049e-09,
        9.0756561938885390979e-08,
        -2.7517406297064545428e-07,
        1.8239629214389227755e-08,
        1.5027403968909827627e-06,
        -4.013867526981545969e-06,
        2.9234449089955446044e-06,
        1.2475304481671778723e-05,
        -4.7318229009055733981e-05,
        6.8284851459573175448e-05,
        2.4031110387097893999e-05,
        -0.0003550375203628474796,
        0.00095328937973738049703,
        -0.0016882755560235047313,
        0.0024914420961078508066,
        -0.0037512085075692412107,
        0.005370914553590063617,
        1.0052589676941592334,
        3.0838856104922207635,
    ];
    const W_GT_16: [f64; 17] = [
        -2.7109920616438573243e-11,
        -2.5556418169965252055e-10,
        1.5076572693500548083e-09,
        -3.7894654401267369937e-09,
        7.6157012080783393804e-09,
        -1.4960026627149240478e-08,
        2.9147953450901080826e-08,
        -6.7711997758452339498e-08,
        2.2900482228026654717e-07,
        -9.9298272942317002539e-07,
        4.5260625972231537039e-06,
        -1.9681778105531670567e-05,
        7.5995277030017761139e-05,
        -0.00021503011930044477347,
        -0.00013871931833623122026,
        1.0103004648645343977,
        4.8499064014085844221,
    ];

    let mut w = -(x * -x).ln_1p();
    let w_lt_625 = w < 6.25;
    let w_lt_16 = w < 16.0;

    let coeffs: &[f64] = if w_lt_625 {
        w -= 3.125;
        &W_LT_625
    } else if w_lt_16 {
        w = w.sqrt() - 3.25;
        &W_LT_16
    } else {
        w = w.sqrt() - 5.0;
        &W_GT_16
    };

    let mut p = coeffs[0];
    for &c in &coeffs[1..] {
        p = c + p * w;
    }
    if x.abs() == 1.0 { f64::INFINITY * x } else { p * x }
}

/// Source `sign_lowering_helper` for floating-point scalars.
pub fn sign_lowering_f64(x: f64) -> f64 {
    if x.is_nan() {
        f64::NAN
    } else if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        0.0
    }
}

/// Source `nextafter_lowering_helper` for `f32`.
pub fn nextafter_f32_lowering(x: f32, y: f32) -> f32 {
    if x.is_nan() || y.is_nan() {
        return f32::NAN;
    }
    if x == y {
        return y;
    }
    let x_bits = x.to_bits();
    let y_bits = y.to_bits();
    let sign_mask = 1_u32 << 31;
    let x_abs = x_bits & !sign_mask;
    let y_abs = y_bits & !sign_mask;
    let x_sign = x_bits & sign_mask;
    let y_sign = y_bits & sign_mask;

    if x_abs == 0 {
        return if y_abs == 0 {
            f32::from_bits(y_bits)
        } else {
            f32::from_bits(y_sign | 1)
        };
    }
    let smaller = (x_abs > y_abs) || (x_sign != y_sign);
    let next = if smaller { x_bits.wrapping_sub(1) } else { x_bits.wrapping_add(1) };
    f32::from_bits(next)
}

/// Source `nextafter_lowering_helper` for `f64`.
pub fn nextafter_f64_lowering(x: f64, y: f64) -> f64 {
    if x.is_nan() || y.is_nan() {
        return f64::NAN;
    }
    if x == y {
        return y;
    }
    let x_bits = x.to_bits();
    let y_bits = y.to_bits();
    let sign_mask = 1_u64 << 63;
    let x_abs = x_bits & !sign_mask;
    let y_abs = y_bits & !sign_mask;
    let x_sign = x_bits & sign_mask;
    let y_sign = y_bits & sign_mask;

    if x_abs == 0 {
        return if y_abs == 0 {
            f64::from_bits(y_bits)
        } else {
            f64::from_bits(y_sign | 1)
        };
    }
    let smaller = (x_abs > y_abs) || (x_sign != y_sign);
    let next = if smaller { x_bits.wrapping_sub(1) } else { x_bits.wrapping_add(1) };
    f64::from_bits(next)
}

/// Source `jax._src.pallas.utils.MeshInfo`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MeshInfo {
    pub mesh_shape: Vec<usize>,
    pub axis_names: Vec<String>,
    pub mesh_strides: Vec<usize>,
}

impl MeshInfo {
    pub fn from_shape_and_names(mesh_shape: Vec<usize>, axis_names: Vec<String>) -> Self {
        let mesh_strides = strides_from_shape(&mesh_shape);
        Self {
            mesh_shape,
            axis_names,
            mesh_strides,
        }
    }
}

// ---------------------------------------------------------------------------
// select_n lowering helper
// ---------------------------------------------------------------------------

/// Source `select_n_lowering_helper`: lower `select_n` into a balanced tree
/// of two-way selects.
pub fn select_n_lowering_helper(
    which: &crate::_src::core::CoreIrValue,
    cases: &[crate::_src::core::CoreIrValue],
) -> Result<crate::_src::core::CoreIrValue, CoreIrError> {
    fn select(
        which: &crate::_src::core::CoreIrValue,
        offset: usize,
        cases: &[crate::_src::core::CoreIrValue],
    ) -> Result<crate::_src::core::CoreIrValue, CoreIrError> {
        if cases.len() == 1 {
            return Ok(cases[0].clone());
        }
        let mid = cases.len() / 2;
        let dtype = crate::_src::numpy::lax_numpy::value_dtype(which)?;
        let bound = NdArrayValue::from_vec_i32(vec![(offset + mid) as i32])
            .cast(dtype)
            .map_err(|error| {
                CoreIrError::Source(SourceError::new(
                    SourceErrorClass::ValueError,
                    error.to_string(),
                ))
            })?;
        let bound = Arc::new(bound) as crate::_src::core::CoreIrValue;
        let condition = crate::_src::lax::lax::lt(which, &bound)?;
        let on_true = select(which, offset, &cases[..mid])?;
        let on_false = select(which, offset + mid, &cases[mid..])?;
        crate::_src::lax::lax::select(&condition, &on_true, &on_false)
    }
    if cases.is_empty() {
        return Err(value_error("select_n_lowering_helper requires at least one case"));
    }
    select(which, 0, cases)
}

// ---------------------------------------------------------------------------
// scan/while -> fori_loop pattern matching
// ---------------------------------------------------------------------------

fn atom_is_var(atom: &crate::_src::core::Atom, var: &crate::_src::core::Var) -> bool {
    matches!(atom, crate::_src::core::Atom::Var(candidate) if candidate == var)
}

fn literal_is_one(atom: &crate::_src::core::Atom) -> bool {
    let crate::_src::core::Atom::Literal(literal) = atom else {
        return false;
    };
    let value = literal.val();
    if let Some(v) = value.downcast_ref::<crate::_src::literals::TypedInt>() {
        return *v.value() == num_bigint::BigInt::from(1);
    }
    if let Some(v) = value.downcast_ref::<crate::_src::literals::TypedFloat>() {
        return v.value() == 1.0;
    }
    if let Some(&v) = value.downcast_ref::<i64>() {
        return v == 1;
    }
    if let Some(&v) = value.downcast_ref::<i32>() {
        return v == 1;
    }
    if let Some(v) = value.downcast_ref::<num_bigint::BigInt>() {
        return *v == num_bigint::BigInt::from(1);
    }
    crate::Array::from_core(value).is_ok_and(|arr| {
        arr.size() == 1
            && match arr.dtype() {
                crate::_src::dtypes::DType::Int32 => arr.as_i32_vec().ok() == Some(vec![1]),
                crate::_src::dtypes::DType::Int64 => arr.as_i64_vec().ok() == Some(vec![1]),
                crate::_src::dtypes::DType::Float32 => arr.as_f32_vec().ok() == Some(vec![1.0]),
                crate::_src::dtypes::DType::Float64 => arr.as_f64_vec().ok() == Some(vec![1.0]),
                _ => false,
            }
    })
}

fn primitive_is(jaxpr: &crate::_src::core::JaxprEqn, name: &str) -> bool {
    jaxpr
        .primitive()
        .name()
        .map(|actual| actual == name)
        .unwrap_or(false)
}

fn index_aval_is_scalar_int(aval: &crate::_src::core::AbstractValueRef) -> bool {
    aval.comparison().is_some_and(|comparison| {
        comparison.shape.is_empty()
            && matches!(
                comparison.dtype,
                crate::_src::dtypes::DType::Int32 | crate::_src::dtypes::DType::Int64
            )
    })
}

/// Source `pattern_match_scan_to_fori_loop`: drop the explicit loop-index
/// increment so the scan body can run as a `fori_loop` body.
pub fn pattern_match_scan_to_fori_loop(
    runtime: &dyn crate::_src::core::JaxprConstructionRuntime,
    jaxpr: &crate::_src::core::Jaxpr,
    num_consts: usize,
    num_carry: usize,
) -> Result<(crate::_src::core::Jaxpr, bool), CoreIrError> {
    let invars = jaxpr.invars().read().expect("jaxpr invars lock").clone();
    let outvars = jaxpr.outvars().read().expect("jaxpr outvars lock").clone();
    let num_extensive_inputs = invars.len() as isize - num_consts as isize - num_carry as isize;
    let num_extensive_outputs = outvars.len() as isize - num_carry as isize;
    if num_extensive_outputs != 0 {
        return Err(value_error(format!(
            "Scan with {num_extensive_outputs} extensive output(s) is not supported."
        )));
    }
    if num_extensive_inputs != 0 {
        return Err(value_error(format!(
            "Scan with {num_extensive_inputs} extensive argument(s) is not supported. Found \
             {num_consts} consts and {num_carry} carry arguments."
        )));
    }
    if num_carry == 0 {
        return Ok((jaxpr.clone(), false));
    }
    let in_index_var = invars[num_consts].clone();
    let out_index_atom = outvars[0].clone();
    if !index_aval_is_scalar_int(&in_index_var.aval()) {
        return Ok((jaxpr.clone(), false));
    }
    let eqns = jaxpr.eqns().read().expect("jaxpr eqns lock").clone();
    let mut found = None;
    for (index, eqn) in eqns.iter().enumerate() {
        if !primitive_is(eqn, "add") {
            continue;
        }
        let eqn_invars = eqn.invars().read().expect("eqn invars lock").clone();
        let eqn_outvars = eqn.outvars().read().expect("eqn outvars lock").clone();
        if eqn_invars.len() == 2
            && atom_is_var(&eqn_invars[0], &in_index_var)
            && literal_is_one(&eqn_invars[1])
            && eqn_outvars.first().is_some_and(|out| atom_is_var(&out_index_atom, out))
        {
            found = Some(index);
            break;
        }
    }
    let Some(eqn_index) = found else {
        return Ok((jaxpr.clone(), false));
    };
    let mut remaining = eqns;
    remaining.remove(eqn_index);
    let replacement = crate::_src::core::JaxprReplacement {
        eqns: Some(Some(remaining)),
        outvars: Some(Some(outvars[1..].to_vec())),
        ..Default::default()
    };
    let rewritten = jaxpr
        .replace(runtime, replacement)
        .map_err(|error| CoreIrError::Source(SourceError::new(SourceErrorClass::TypeError, error.to_string())))?;
    Ok((rewritten, true))
}

/// Source `pattern_match_while_to_fori_loop`: recognize a counted `while`
/// loop and rewrite the body for `fori_loop`.
///
/// Returns `(Some(jaxpr), None)` on success and `(None, Some(reason))` when the
/// loop does not match, matching the source's failure messages.
pub fn pattern_match_while_to_fori_loop(
    runtime: &dyn crate::_src::core::JaxprConstructionRuntime,
    cond_jaxpr: &crate::_src::core::Jaxpr,
    cond_nconsts: usize,
    body_jaxpr: &crate::_src::core::Jaxpr,
    body_nconsts: usize,
) -> Result<(Option<crate::_src::core::Jaxpr>, Option<String>), CoreIrError> {
    if cond_nconsts != 0 {
        return Ok((
            None,
            Some("Conditional jaxpr can't contain consts.".to_owned()),
        ));
    }
    let cond_invars = cond_jaxpr.invars().read().expect("cond invars lock").clone();
    if cond_invars.len() < 2 {
        return Ok((
            None,
            Some("Conditional jaxpr have only two carry args.".to_owned()),
        ));
    }
    let first = cond_invars[0].aval();
    let second = cond_invars[1].aval();
    if !index_aval_is_scalar_int(&first) {
        return Ok((
            None,
            Some("First conditional jaxpr carry arg is not a scalar int.".to_owned()),
        ));
    }
    if !index_aval_is_scalar_int(&second) {
        return Ok((
            None,
            Some("Second conditional jaxpr carry arg is not a scalar int.".to_owned()),
        ));
    }
    let v1 = cond_invars[0].clone();
    let v2 = cond_invars[1].clone();
    let cond_outvars = cond_jaxpr.outvars().read().expect("cond outvars lock").clone();
    let outvar = cond_outvars[0].clone();
    if outvar
        .aval()
        .comparison()
        .map(|comparison| comparison.dtype)
        != Some(crate::_src::dtypes::DType::Bool)
    {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::AssertionError,
            "conditional output must be a bool",
        )));
    }
    let cond_eqns = cond_jaxpr.eqns().read().expect("cond eqns lock").clone();
    if cond_eqns.len() != 1 {
        return Ok((
            None,
            Some("Non-trivial conditional jaxprs not supported.".to_owned()),
        ));
    }
    let eqn = cond_eqns[0].clone();
    if !primitive_is(&eqn, "lt") {
        return Ok((
            None,
            Some("Non-trivial conditional jaxprs not supported.".to_owned()),
        ));
    }
    let eqn_invars = eqn.invars().read().expect("eqn invars lock").clone();
    let eqn_outvars = eqn.outvars().read().expect("eqn outvars lock").clone();
    if eqn_outvars.len() != 1 || !atom_is_var(&outvar, &eqn_outvars[0]) {
        return Ok((
            None,
            Some("Non-trivial conditional jaxprs not supported.".to_owned()),
        ));
    }
    if eqn_invars.len() != 2
        || !atom_is_var(&eqn_invars[0], &v1)
        || !atom_is_var(&eqn_invars[1], &v2)
    {
        return Ok((
            None,
            Some("Non-trivial conditional jaxprs not supported.".to_owned()),
        ));
    }
    let body_invars = body_jaxpr.invars().read().expect("body invars lock").clone();
    let body_outvars = body_jaxpr.outvars().read().expect("body outvars lock").clone();
    if body_invars.len() < body_nconsts + 2 || body_outvars.len() < 2 {
        return Ok((
            None,
            Some("Loop index not incremented in body.".to_owned()),
        ));
    }
    let body_v1 = body_invars[body_nconsts].clone();
    let body_v2 = body_invars[body_nconsts + 1].clone();
    let body_vo1 = body_outvars[0].clone();
    let body_vo2 = body_outvars[1].clone();
    if !atom_is_var(&body_vo2, &body_v2) {
        return Ok((None, Some("Loop upper bound is not constant.".to_owned())));
    }
    let body_eqns = body_jaxpr.eqns().read().expect("body eqns lock").clone();
    let mut found = None;
    for (index, eqn) in body_eqns.iter().enumerate() {
        if !primitive_is(eqn, "add") {
            continue;
        }
        let in_ = eqn.invars().read().expect("eqn invars lock").clone();
        let out = eqn.outvars().read().expect("eqn outvars lock").clone();
        if in_.len() == 2
            && atom_is_var(&in_[0], &body_v1)
            && literal_is_one(&in_[1])
            && out.first().is_some_and(|candidate| atom_is_var(&body_vo1, candidate))
        {
            found = Some(index);
            break;
        }
    }
    let Some(eqn_index) = found else {
        return Ok((None, Some("Loop index not incremented in body.".to_owned())));
    };
    let mut new_invars = body_invars[..body_nconsts].to_vec();
    new_invars.push(body_v1);
    new_invars.extend_from_slice(&body_invars[body_nconsts + 2..]);
    let new_outvars = body_outvars[2..].to_vec();
    let mut remaining = body_eqns;
    remaining.remove(eqn_index);
    let mut debug_info_replacement = crate::_src::linear_util::DebugInfoReplacement::default();
    if let Some(arg_names) = body_jaxpr.debug_info().arg_names() {
        let mut names: Vec<String> = arg_names.to_vec();
        if names.len() > body_nconsts {
            names[body_nconsts] = String::new();
        }
        if names.len() > body_nconsts + 2 {
            names.drain(body_nconsts + 1..body_nconsts + 2);
        }
        debug_info_replacement.arg_names = Some(Some(names));
    }
    let mut debug_info = body_jaxpr.debug_info().as_ref().clone();
    debug_info = debug_info.replace(debug_info_replacement);
    let replacement = crate::_src::core::JaxprReplacement {
        invars: Some(Some(new_invars)),
        outvars: Some(Some(new_outvars)),
        eqns: Some(Some(remaining)),
        debug_info: Some(debug_info),
        ..Default::default()
    };
    let rewritten = body_jaxpr
        .replace(runtime, replacement)
        .map_err(|error| CoreIrError::Source(SourceError::new(SourceErrorClass::TypeError, error.to_string())))?;
    Ok((Some(rewritten), None))
}

// ---------------------------------------------------------------------------
// Lowering helpers with dtype dispatch
// ---------------------------------------------------------------------------

/// Source `erf_inv_lowering_helper`: float32/float64 polynomial helpers, or a
/// `NotImplementedError` for other dtypes.
pub fn erf_inv_lowering_helper(
    dtype: crate::_src::dtypes::DType,
    value: f64,
) -> Result<f64, CoreIrError> {
    match dtype {
        crate::_src::dtypes::DType::Float32 => {
            Ok(f64::from(erf_inv_32_lowering_helper(value as f32)))
        }
        crate::_src::dtypes::DType::Float64 => Ok(erf_inv_64_lowering_helper(value)),
        other => Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::NotImplementedError,
            format!(
                "erf_inv_lowering_helper not implemented for {}",
                crate::_src::lax::utils::dtype_to_string(other)
            ),
        ))),
    }
}

/// Source `sign_lowering_helper`: dtype-dispatched sign without a `sign`
/// primitive (unsigned, integer and floating branches).
pub fn sign_lowering_helper(
    x: &crate::_src::core::CoreIrValue,
) -> Result<crate::_src::core::CoreIrValue, CoreIrError> {
    use crate::_src::dtypes::{DTypeKind, isdtype};
    use crate::_src::lax::lax;

    let dtype = crate::_src::numpy::lax_numpy::value_dtype(x)?;
    if isdtype(dtype, DTypeKind::UnsignedInteger) {
        let nonzero = lax::ne(x, &zero_like(x)?)?;
        return lax::convert_element_type(&nonzero, dtype);
    }
    if isdtype(dtype, DTypeKind::Integral) {
        let zero = zero_like(x)?;
        let positive = lax::gt(x, &zero)?;
        let negative = lax::lt(x, &zero)?;
        let positive = lax::convert_element_type(&positive, dtype)?;
        let negative = lax::convert_element_type(&negative, dtype)?;
        return lax::sub(&positive, &negative);
    }
    if isdtype(dtype, DTypeKind::RealFloating) {
        let zero = zero_like(x)?;
        let positive = lax::convert_element_type(&lax::gt(x, &zero)?, dtype)?;
        let negative = lax::convert_element_type(&lax::lt(x, &zero)?, dtype)?;
        let out = lax::sub(&positive, &negative)?;
        let isnan = lax::ne(x, x)?;
        let nan = crate::_src::pallas::primitives::uninitialized_value(&[], dtype)?;
        return lax::select(&isnan, &nan, &out);
    }
    Err(CoreIrError::Source(SourceError::new(
        SourceErrorClass::NotImplementedError,
        format!(
            "sign_lowering_helper not implemented for {}",
            crate::_src::lax::utils::dtype_to_string(dtype)
        ),
    )))
}

fn zero_like(
    x: &crate::_src::core::CoreIrValue,
) -> Result<crate::_src::core::CoreIrValue, CoreIrError> {
    let dtype = crate::_src::numpy::lax_numpy::value_dtype(x)?;
    let zeros = NdArrayValue::zeros(Vec::new(), dtype).map_err(|error| {
        CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            error.to_string(),
        ))
    })?;
    Ok(Arc::new(zeros) as crate::_src::core::CoreIrValue)
}



/// Source `ShapedAbstractValue` protocol: a value with `shape` and `dtype`.
pub trait ShapedAbstractValue {
    /// The value's shape.
    fn shape(&self) -> Vec<usize>;
    /// The value's dtype.
    fn dtype(&self) -> crate::_src::dtypes::DType;
}

impl ShapedAbstractValue for crate::_src::core::AbstractValueRef {
    fn shape(&self) -> Vec<usize> {
        self.comparison()
            .map(|comparison| {
                comparison
                    .shape
                    .iter()
                    .map(|dim| dim.to_string().parse::<usize>().unwrap_or(0))
                    .collect()
            })
            .unwrap_or_default()
    }

    fn dtype(&self) -> crate::_src::dtypes::DType {
        self.comparison()
            .map(|comparison| comparison.dtype)
            .unwrap_or(crate::_src::dtypes::DType::Float32)
    }
}
