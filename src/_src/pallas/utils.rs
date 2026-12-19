//! Port of `jax/_src/pallas/utils.py` (tiling arithmetic and lowering helpers).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

/// Ceiling integer division `a / b` for non-negative `usize`.
pub fn cdiv(a: usize, b: usize) -> usize {
    if b == 0 { 0 } else { a.div_ceil(b) }
}

/// Exact signed ceiling division matching `jax._src.pallas.utils.cdiv`.
pub fn cdiv_signed(a: i64, b: i64) -> i64 {
    let n = a + b - 1;
    if (n < 0) != (b < 0) {
        -((-n).div_euclid(b))
    } else {
        n.div_euclid(b)
    }
}

/// Rounds `a` up to the nearest multiple of `alignment`.
pub fn align_to(a: i64, alignment: i64) -> i64 {
    cdiv_signed(a, alignment) * alignment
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
        Ok(1_i64 << (64 - (x - 1).leading_zeros()))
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
