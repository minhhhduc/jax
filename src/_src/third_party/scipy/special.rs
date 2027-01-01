//! Front-end contract for `jax._src.third_party.scipy.special`.
//!
//! The pinned source composes `lax` primitives (`abs`, `fmod`, `sinpi`,
//! `cospi`, `polyval`, `where`, `isinf`) and lowers through the backend, so
//! this module does the same: every array operation below is a translated
//! primitive, never a host kernel or a loop over device values.

use std::f64::consts::PI;

use crate::_src::core::{value_error, CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::dtypes::{DType, DTypeKind, FinfoValueError};
use crate::_src::lax::lax::{self, add, div, gt, lt, mul, neg, sub};
use crate::_src::lax::other::scalar_of_dtype;
use crate::_src::lax::trig::{cospi_core, sinpi_core};
use crate::_src::numpy::lax_numpy as jnp;
use crate::_src::numpy::ufuncs::{fmod, isinf};
use crate::_src::scipy::stats::promote_args_inexact;

fn source_error(class: SourceErrorClass, message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(class, message))
}

fn not_implemented(message: impl Into<String>) -> CoreIrError {
    source_error(SourceErrorClass::NotImplementedError, message)
}

fn unsupported_dtype(dtype: DType) -> CoreIrError {
    not_implemented(format!(
        "Support for {} dtype is not implemented yet.",
        dtype.name()
    ))
}

/// `dtypes.finfo(dtype).bits`, which the source requires to be an inexact dtype.
fn float_bits(dtype: DType) -> Result<u16, CoreIrError> {
    match (dtype.kind(), dtype.bits()) {
        (DTypeKind::RealFloating, Some(bits)) => Ok(bits),
        _ => Err(value_error(FinfoValueError::for_dtype(dtype).to_string())),
    }
}

/// `jnp.polyval`: Horner evaluation of descending-power coefficients.
fn polyval(coeffs: &[f64], t: &CoreIrValue, dtype: DType) -> Result<CoreIrValue, CoreIrError> {
    let (first, rest) = coeffs
        .split_first()
        .ok_or_else(|| value_error("polyval requires coefficients"))?;
    rest.iter()
        .try_fold(scalar_of_dtype(*first, dtype)?, |acc, &c| {
            add(&mul(&acc, t)?, &scalar_of_dtype(c, dtype)?)
        })
}

/// Source `_sincospisquaredhalf`.
pub fn _sincospisquaredhalf(x: &CoreIrValue) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    let orig_dtype = jnp::value_dtype(x)?;
    let x = if float_bits(orig_dtype)? < 32 {
        jnp::astype(x, DType::Float32)?
    } else {
        x.clone()
    };
    let dtype = jnp::value_dtype(&x)?;
    let f = |value: f64| scalar_of_dtype(value, dtype);
    let x = lax::abs(&x)?;
    // s = x % 2, r = s * (x - s / 2) = (x * x / 2) % 2 without cancellation.
    let s = fmod(&x, &f(2.0)?)?;
    let r = mul(&s, &sub(&x, &div(&s, &f(2.0)?)?)?)?;
    let mut sinpi = sinpi_core(&r)?;
    let mut cospi = cospi_core(&r)?;
    if orig_dtype != dtype {
        sinpi = jnp::astype(&sinpi, orig_dtype)?;
        cospi = jnp::astype(&cospi, orig_dtype)?;
    }
    Ok((sinpi, cospi))
}

/// Source `sincospisquaredhalf` (`api.jit(_sincospisquaredhalf)`).
pub fn sincospisquaredhalf(x: &CoreIrValue) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    _sincospisquaredhalf(x)
}

/// Source `_sincospisquaredhalf_jvp`: `(sinpi, cospi)` and their tangents.
pub fn _sincospisquaredhalf_jvp(
    x: &CoreIrValue,
    x_dot: &CoreIrValue,
) -> Result<((CoreIrValue, CoreIrValue), (CoreIrValue, CoreIrValue)), CoreIrError> {
    let (sinpi, cospi) = _sincospisquaredhalf(x)?;
    let dtype = jnp::value_dtype(x)?;
    let scale = mul(&mul(&scalar_of_dtype(PI, dtype)?, x)?, x_dot)?;
    Ok((
        (sinpi.clone(), cospi.clone()),
        (mul(&cospi, &scale)?, neg(&mul(&sinpi, &scale)?)?),
    ))
}

// Cephes Fresnel coefficients from `jax/_src/third_party/scipy/special.py`,
// descending degree order for `jnp.polyval`.
const FRESNL_SN_32: [f64; 7] = [
    1.647629463788700e-9,
    -1.522754752581096e-7,
    8.424748808502400e-6,
    -3.120693124703272e-4,
    7.244727626597022e-3,
    -9.228055941124598e-2,
    5.235987735681432e-1,
];
const FRESNL_CN_32: [f64; 7] = [
    1.416802502367354e-8,
    -1.157231412229871e-6,
    5.387223446683264e-5,
    -1.604381798862293e-3,
    2.818489036795073e-2,
    -2.467398198317899e-1,
    9.999999760004487e-1,
];
const FRESNL_FN_32: [f64; 8] = [
    -1.903009855649792e12,
    1.355942388050252e11,
    -4.158143148511033e9,
    7.343848463587323e7,
    -8.732356681548485e5,
    8.560515466275470e3,
    -1.032877601091159e2,
    2.999401847870011e0,
];
const FRESNL_GN_32: [f64; 8] = [
    -1.860843997624650e11,
    1.278350673393208e10,
    -3.779387713202229e8,
    6.492611570598858e6,
    -7.787789623358162e4,
    8.602931494734327e2,
    -1.493439396592284e1,
    9.999841934744914e-1,
];
const FRESNL_SN_64: [f64; 6] = [
    -2.99181919401019853726e3,
    7.08840045257738576863e5,
    -6.29741486205862506537e7,
    2.54890880573376359104e9,
    -4.42979518059697779103e10,
    3.18016297876567817986e11,
];
const FRESNL_SD_64: [f64; 7] = [
    1.00000000000000000000e0,
    2.81376268889994315696e2,
    4.55847810806532581675e4,
    5.17343888770096400730e6,
    4.19320245898111231129e8,
    2.24411795645340920940e10,
    6.07366389490084639049e11,
];
const FRESNL_CN_64: [f64; 6] = [
    -4.98843114573573548651e-8,
    9.50428062829859605134e-6,
    -6.45191435683965050962e-4,
    1.88843319396703850064e-2,
    -2.05525900955013891793e-1,
    9.99999999999999998822e-1,
];
const FRESNL_CD_64: [f64; 7] = [
    3.99982968972495980367e-12,
    9.15439215774657478799e-10,
    1.25001862479598821474e-7,
    1.22262789024179030997e-5,
    8.68029542941784300606e-4,
    4.12142090722199792936e-2,
    1.00000000000000000118e0,
];
const FRESNL_FN_64: [f64; 10] = [
    4.21543555043677546506e-1,
    1.43407919780758885261e-1,
    1.15220955073585758835e-2,
    3.45017939782574027900e-4,
    4.63613749287867322088e-6,
    3.05568983790257605827e-8,
    1.02304514164907233465e-10,
    1.72010743268161828879e-13,
    1.34283276233062758925e-16,
    3.76329711269987889006e-20,
];
const FRESNL_FD_64: [f64; 11] = [
    1.00000000000000000000e0,
    7.51586398353378947175e-1,
    1.16888925859191382142e-1,
    6.44051526508858611005e-3,
    1.55934409164153020873e-4,
    1.84627567348930545870e-6,
    1.12699224763999035261e-8,
    3.60140029589371370404e-11,
    5.88754533621578410010e-14,
    4.52001434074129701496e-17,
    1.25443237090011264384e-20,
];
const FRESNL_GN_64: [f64; 11] = [
    5.04442073643383265887e-1,
    1.97102833525523411709e-1,
    1.87648584092575249293e-2,
    6.84079380915393090172e-4,
    1.15138826111884280931e-5,
    9.82852443688422223854e-8,
    4.45344415861750144738e-10,
    1.08268041139020870318e-12,
    1.37555460633261799868e-15,
    8.36354435630677421531e-19,
    1.86958710162783235106e-22,
];
const FRESNL_GD_64: [f64; 12] = [
    1.00000000000000000000e0,
    1.47495759925128324529e0,
    3.37748989120019970451e-1,
    2.53603741420338795122e-2,
    8.14679107184306179049e-4,
    1.27545075667729118702e-5,
    1.04314589657571990585e-7,
    4.60680728146520428211e-10,
    1.10273215066240270757e-12,
    1.38796531259578871258e-15,
    8.39158816283118707363e-19,
    1.86958710162783236342e-22,
];

/// Source `_fresnel` (SciPy's Cephes `fresnl`/`fresnlf` translation).
pub fn _fresnel(xxa: &CoreIrValue) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    let original_dtype = jnp::value_dtype(xxa)?;
    let single_precision = match original_dtype {
        // Half-precision series expansions overflow or lose accuracy, so the
        // source upcasts them to single precision.
        DType::Float32 | DType::Float16 | DType::Bfloat16 => true,
        DType::Float64 => false,
        other => return Err(unsupported_dtype(other)),
    };
    let xxa = if single_precision {
        jnp::astype(xxa, DType::Float32)?
    } else {
        xxa.clone()
    };
    let dtype = jnp::value_dtype(&xxa)?;
    let f = |value: f64| scalar_of_dtype(value, dtype);
    let half = f(0.5)?;
    let one = f(1.0)?;
    let pi = f(PI)?;

    let x = lax::abs(&xxa)?;
    let x2 = mul(&x, &x)?;

    // Small x values
    let t = mul(&x2, &x2)?;
    let (s_small, c_small) = if single_precision {
        (
            mul(&mul(&x, &x2)?, &polyval(&FRESNL_SN_32, &t, dtype)?)?,
            mul(&x, &polyval(&FRESNL_CN_32, &t, dtype)?)?,
        )
    } else {
        (
            div(
                &mul(&mul(&x, &x2)?, &polyval(&FRESNL_SN_64, &t, dtype)?)?,
                &polyval(&FRESNL_SD_64, &t, dtype)?,
            )?,
            div(
                &mul(&x, &polyval(&FRESNL_CN_64, &t, dtype)?)?,
                &polyval(&FRESNL_CD_64, &t, dtype)?,
            )?,
        )
    };

    // Large x values (`s_inf = c_inf = 0.5`)
    let (sinpi, cospi) = _sincospisquaredhalf(&x)?;
    let (s_large, c_large) = if single_precision {
        (half.clone(), half.clone())
    } else {
        let inv = div(&one, &mul(&pi, &x)?)?;
        (
            sub(&half, &mul(&inv, &cospi)?)?,
            add(&half, &mul(&inv, &sinpi)?)?,
        )
    };

    // Other x values
    let t = mul(&pi, &x2)?;
    let u = div(&one, &mul(&t, &t)?)?;
    let t = div(&one, &t)?;
    let (f_asym, g_asym) = if single_precision {
        (
            sub(&one, &mul(&u, &polyval(&FRESNL_FN_32, &u, dtype)?)?)?,
            mul(&t, &polyval(&FRESNL_GN_32, &u, dtype)?)?,
        )
    } else {
        (
            sub(
                &one,
                &div(
                    &mul(&u, &polyval(&FRESNL_FN_64, &u, dtype)?)?,
                    &polyval(&FRESNL_FD_64, &u, dtype)?,
                )?,
            )?,
            div(
                &mul(&t, &polyval(&FRESNL_GN_64, &u, dtype)?)?,
                &polyval(&FRESNL_GD_64, &u, dtype)?,
            )?,
        )
    };

    let t = mul(&pi, &x)?;
    let c_other = add(
        &half,
        &div(&sub(&mul(&f_asym, &sinpi)?, &mul(&g_asym, &cospi)?)?, &t)?,
    )?;
    let s_other = sub(
        &half,
        &div(&add(&mul(&f_asym, &cospi)?, &mul(&g_asym, &sinpi)?)?, &t)?,
    )?;

    let infinite = isinf(&xxa)?;
    let small = lt(&x2, &f(2.5625)?)?;
    let large = gt(&x, &f(36974.0)?)?;
    let pick = |small_value: &CoreIrValue,
                large_value: &CoreIrValue,
                other_value: &CoreIrValue|
     -> Result<CoreIrValue, CoreIrError> {
        jnp::where_(
            &infinite,
            &half,
            &jnp::where_(
                &small,
                small_value,
                &jnp::where_(&large, large_value, other_value)?,
            )?,
        )
    };
    let s = pick(&s_small, &s_large, &s_other)?;
    let c = pick(&c_small, &c_large, &c_other)?;

    let negative = lt(&xxa, &f(0.0)?)?;
    let s = jnp::where_(&negative, &neg(&s)?, &s)?;
    let c = jnp::where_(&negative, &neg(&c)?, &c)?;

    if original_dtype != dtype {
        Ok((
            jnp::astype(&s, original_dtype)?,
            jnp::astype(&c, original_dtype)?,
        ))
    } else {
        Ok((s, c))
    }
}

/// The Fresnel integrals, returning `(S, C)` in source order.
pub fn fresnel(x: &CoreIrValue) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    let xxa = promote_args_inexact(&[x])?
        .into_iter()
        .next()
        .ok_or_else(|| value_error("promote_args_inexact returned no values"))?;
    let dtype = jnp::value_dtype(&xxa)?;
    if dtype.kind() == DTypeKind::ComplexFloating {
        return Err(not_implemented(
            "Support for complex-valued inputs is not implemented yet.",
        ));
    }
    if !matches!(
        dtype,
        DType::Float16 | DType::Bfloat16 | DType::Float32 | DType::Float64
    ) {
        return Err(unsupported_dtype(dtype));
    }
    _fresnel(&xxa)
}

/// Source `_fresnel_jvp`: `(S, C)` and their tangents.
pub fn _fresnel_jvp(
    x: &CoreIrValue,
    x_dot: &CoreIrValue,
) -> Result<((CoreIrValue, CoreIrValue), (CoreIrValue, CoreIrValue)), CoreIrError> {
    let result = _fresnel(x)?;
    let (sinpi, cospi) = _sincospisquaredhalf(x)?;
    Ok((result, (mul(&sinpi, x_dot)?, mul(&cospi, x_dot)?)))
}

pub use crate::scipy::special::*;
