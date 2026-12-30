use super::*;

/// wrapping arithmetic, with the sign following the (masked) exponent's parity. `0 ** 0` is 1
/// and other zero bases stay 0 — this matches the values Python JAX produces for `jnp.power`
/// on integer dtypes (including negative exponents, which are not errors there).
fn xla_int_power(base: i128, exponent: i128) -> i128 {
    if base == 0 {
        return if exponent == 0 { 1 } else { 0 };
    }
    let power = (exponent as u128) & 63;
    let magnitude = base.unsigned_abs();
    let mut result: u128 = 1;
    for _ in 0..power {
        result = result.wrapping_mul(magnitude);
    }
    if base < 0 && (power & 1) == 1 {
        -(result as i128)
    } else {
        result as i128
    }
}

/// Binary operations implemented by the host-array layer.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BinOp {
    Add,
    Subtract,
    Multiply,
    TrueDivide,
    FloorDivide,
    Remainder,
    Power,
    Maximum,
    Minimum,
    BitwiseAnd,
    BitwiseOr,
    BitwiseXor,
    LogicalAnd,
    LogicalOr,
    Equal,
    NotEqual,
    Less,
    LessEqual,
    Greater,
    GreaterEqual,
}

impl BinOp {
    pub fn name(self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::Subtract => "subtract",
            Self::Multiply => "multiply",
            Self::TrueDivide => "true_divide",
            Self::FloorDivide => "floor_divide",
            Self::Remainder => "remainder",
            Self::Power => "power",
            Self::Maximum => "maximum",
            Self::Minimum => "minimum",
            Self::BitwiseAnd => "bitwise_and",
            Self::BitwiseOr => "bitwise_or",
            Self::BitwiseXor => "bitwise_xor",
            Self::LogicalAnd => "logical_and",
            Self::LogicalOr => "logical_or",
            Self::Equal => "equal",
            Self::NotEqual => "not_equal",
            Self::Less => "less",
            Self::LessEqual => "less_equal",
            Self::Greater => "greater",
            Self::GreaterEqual => "greater_equal",
        }
    }

    fn is_comparison(self) -> bool {
        matches!(
            self,
            Self::Equal
                | Self::NotEqual
                | Self::Less
                | Self::LessEqual
                | Self::Greater
                | Self::GreaterEqual
        )
    }

    fn is_logical(self) -> bool {
        matches!(self, Self::LogicalAnd | Self::LogicalOr)
    }

    fn is_bitwise(self) -> bool {
        matches!(self, Self::BitwiseAnd | Self::BitwiseOr | Self::BitwiseXor)
    }
}

/// Unary operations implemented by the host-array layer.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum UnOp {
    Negative,
    Abs,
    Sign,
    Square,
    Sqrt,
    Exp,
    Log,
    Sin,
    Cos,
    Tan,
    Floor,
    Ceil,
    IsFinite,
    IsInf,
    IsNan,
    LogicalNot,
    BitwiseNot,
    Conjugate,
    Reciprocal,
}

impl UnOp {
    pub fn name(self) -> &'static str {
        match self {
            Self::Negative => "negative",
            Self::Abs => "absolute",
            Self::Sign => "sign",
            Self::Square => "square",
            Self::Sqrt => "sqrt",
            Self::Exp => "exp",
            Self::Log => "log",
            Self::Sin => "sin",
            Self::Cos => "cos",
            Self::Tan => "tan",
            Self::Floor => "floor",
            Self::Ceil => "ceil",
            Self::IsFinite => "isfinite",
            Self::IsInf => "isinf",
            Self::IsNan => "isnan",
            Self::LogicalNot => "logical_not",
            Self::BitwiseNot => "invert",
            Self::Conjugate => "conjugate",
            Self::Reciprocal => "reciprocal",
        }
    }

    fn is_float_math(self) -> bool {
        matches!(
            self,
            Self::Sqrt
                | Self::Exp
                | Self::Log
                | Self::Sin
                | Self::Cos
                | Self::Tan
                | Self::Floor
                | Self::Ceil
                | Self::Reciprocal
        )
    }
}

pub(super) fn bool_value(value: Num) -> bool {
    match value {
        Num::I(inner) => inner != 0,
        Num::U(inner) => inner != 0,
        Num::F(inner) => inner != 0.0,
        Num::C(re, im) => re != 0.0 || im != 0.0,
    }
}

fn py_floor_div(left: i128, right: i128) -> i128 {
    let quotient = left / right;
    let remainder = left % right;
    if remainder != 0 && ((remainder < 0) != (right < 0)) {
        quotient - 1
    } else {
        quotient
    }
}

fn py_remainder(left: i128, right: i128) -> i128 {
    left - right * py_floor_div(left, right)
}


fn bits_to_int(bits: &NdArrayStorage) -> Vec<u128> {
    match bits {
        NdArrayStorage::Bool(values) => values.iter().map(|v| u128::from(u8::from(*v))).collect(),
        NdArrayStorage::I8(values) => values.iter().map(|v| *v as u128).collect(),
        NdArrayStorage::I16(values) => values.iter().map(|v| *v as u128).collect(),
        NdArrayStorage::I32(values) => values.iter().map(|v| *v as u128).collect(),
        NdArrayStorage::I64(values) => values.iter().map(|v| *v as u128).collect(),
        NdArrayStorage::U8(values) => values.iter().map(|v| u128::from(*v)).collect(),
        NdArrayStorage::U16(values) => values.iter().map(|v| u128::from(*v)).collect(),
        NdArrayStorage::U32(values) => values.iter().map(|v| u128::from(*v)).collect(),
        NdArrayStorage::U64(values) => values.iter().map(|v| u128::from(*v)).collect(),
        other => unreachable!("expected integer storage, found {}", other.dtype()),
    }
}


fn binary_ints(
    left: &NdArrayStorage,
    right: &NdArrayStorage,
    operation: BinOp,
    dtype: DType,
) -> Result<NdArrayStorage, NdArrayValueError> {
    if !matches!(
        operation,
        BinOp::Add
            | BinOp::Subtract
            | BinOp::Multiply
            | BinOp::Maximum
            | BinOp::Minimum
            | BinOp::BitwiseAnd
            | BinOp::BitwiseOr
            | BinOp::BitwiseXor
            | BinOp::FloorDivide
            | BinOp::Remainder
            | BinOp::Power
    ) {
        return Err(NdArrayValueError::UnsupportedOperation {
            operation: operation.name(),
            dtype,
        });
    }
    let signed = is_signed_dtype(dtype);
    let bits = int_bits(dtype);
    let modulus = 1u128 << bits;
    let half = 1u128 << (bits - 1);
    let to_signed = |raw: u128| -> i128 {
        if signed && raw >= half {
            raw as i128 - modulus as i128
        } else {
            raw as i128
        }
    };
    let apply = |left: u128, right: u128| -> u128 {
        let left = left % modulus;
        let right = right % modulus;
        let left_signed = to_signed(left);
        let right_signed = to_signed(right);
        let value = match operation {
            BinOp::Add => left.wrapping_add(right),
            BinOp::Subtract => left.wrapping_sub(right),
            BinOp::Multiply => left.wrapping_mul(right),
            BinOp::Maximum => {
                if signed {
                    if left_signed >= right_signed { left } else { right }
                } else if left >= right {
                    left
                } else {
                    right
                }
            }
            BinOp::Minimum => {
                if signed {
                    if left_signed <= right_signed { left } else { right }
                } else if left <= right {
                    left
                } else {
                    right
                }
            }
            BinOp::BitwiseAnd => left & right,
            BinOp::BitwiseOr => left | right,
            BinOp::BitwiseXor => left ^ right,
            BinOp::FloorDivide => {
                if right == 0 {
                    modulus.wrapping_sub(2)
                } else if signed {
                    py_floor_div(left_signed, right_signed) as u128
                } else {
                    left / right
                }
            }
            BinOp::Remainder => {
                if right == 0 {
                    0
                } else if signed {
                    py_remainder(left_signed, right_signed) as u128
                } else {
                    left % right
                }
            }
            BinOp::Power => {
                let base = if signed { left_signed } else { left as i128 };
                let exponent = if signed { right_signed } else { right as i128 };
                xla_int_power(base, exponent) as u128
            }
            _ => unreachable!("validated integer operation"),
        };
        value % modulus
    };
    let lv = Array1::from_vec(bits_to_int(left));
    let rv = Array1::from_vec(bits_to_int(right));
    let out = Zip::from(&lv).and(&rv).map_collect(|&a, &b| apply(a, b));
    let values: Vec<Num> = out
        .iter()
        .map(|&value| if signed { Num::I(to_signed(value)) } else { Num::U(value) })
        .collect();
    Ok(nums_to_storage(&values, dtype))
}

fn binary_floats(
    left: &NdArrayStorage,
    right: &NdArrayStorage,
    operation: BinOp,
    dtype: DType,
) -> Result<NdArrayStorage, NdArrayValueError> {
    if !matches!(
        operation,
        BinOp::Add
            | BinOp::Subtract
            | BinOp::Multiply
            | BinOp::TrueDivide
            | BinOp::FloorDivide
            | BinOp::Remainder
            | BinOp::Power
            | BinOp::Maximum
            | BinOp::Minimum
    ) {
        return Err(NdArrayValueError::UnsupportedOperation {
            operation: operation.name(),
            dtype,
        });
    }
    let apply_f32 = |a: f32, b: f32| -> f32 {
        match operation {
            BinOp::Add => a + b,
            BinOp::Subtract => a - b,
            BinOp::Multiply => a * b,
            BinOp::TrueDivide => a / b,
            BinOp::FloorDivide => (a / b).floor(),
            BinOp::Remainder => numpy_float_remainder(f64::from(a), f64::from(b)) as f32,
            BinOp::Power => f64::from(a).powf(f64::from(b)) as f32,
            BinOp::Maximum => {
                if a.is_nan() || b.is_nan() {
                    f32::NAN
                } else {
                    a.max(b)
                }
            }
            BinOp::Minimum => {
                if a.is_nan() || b.is_nan() {
                    f32::NAN
                } else {
                    a.min(b)
                }
            }
            _ => unreachable!("validated float operation"),
        }
    };
    let apply_f64 = |a: f64, b: f64| -> f64 {
        match operation {
            BinOp::Add => a + b,
            BinOp::Subtract => a - b,
            BinOp::Multiply => a * b,
            BinOp::TrueDivide => a / b,
            BinOp::FloorDivide => (a / b).floor(),
            BinOp::Remainder => numpy_float_remainder(a, b),
            BinOp::Power => a.powf(b),
            BinOp::Maximum => {
                if a.is_nan() || b.is_nan() {
                    f64::NAN
                } else {
                    a.max(b)
                }
            }
            BinOp::Minimum => {
                if a.is_nan() || b.is_nan() {
                    f64::NAN
                } else {
                    a.min(b)
                }
            }
            _ => unreachable!("validated float operation"),
        }
    };
    if dtype == DType::Float32
        && let (NdArrayStorage::F32(lv), NdArrayStorage::F32(rv)) = (left, right)
    {
        let lv = Array1::from_vec(lv.clone());
        let rv = Array1::from_vec(rv.clone());
        let out = Zip::from(&lv).and(&rv).map_collect(|&a, &b| apply_f32(a, b));
        return Ok(NdArrayStorage::F32(out.to_vec()));
    }
    if dtype == DType::Float64
        && let (NdArrayStorage::F64(lv), NdArrayStorage::F64(rv)) = (left, right)
    {
        let lv = Array1::from_vec(lv.clone());
        let rv = Array1::from_vec(rv.clone());
        let out = Zip::from(&lv).and(&rv).map_collect(|&a, &b| apply_f64(a, b));
        return Ok(NdArrayStorage::F64(out.to_vec()));
    }
    let lv = Array1::from_vec(float_values(left));
    let rv = Array1::from_vec(float_values(right));
    let out = Zip::from(&lv)
        .and(&rv)
        .map_collect(|&a, &b| Num::F(apply_f64(a, b)));
    Ok(nums_to_storage(&out.to_vec(), dtype))
}

fn float_values(storage: &NdArrayStorage) -> Vec<f64> {
    match storage {
        NdArrayStorage::F32(values) => values.iter().map(|value| f64::from(*value)).collect(),
        NdArrayStorage::F64(values) => values.clone(),
        other => unreachable!("expected float storage, found {}", other.dtype()),
    }
}

fn numpy_float_remainder(left: f64, right: f64) -> f64 {
    if right == 0.0 {
        return f64::NAN;
    }
    left - right * (left / right).floor()
}

fn complex_values(storage: &NdArrayStorage) -> Vec<Complex64> {
    match storage {
        NdArrayStorage::C64(values) => values
            .iter()
            .map(|value| Complex64::new(f64::from(value.re), f64::from(value.im)))
            .collect(),
        NdArrayStorage::C128(values) => values.clone(),
        other => unreachable!("expected complex storage, found {}", other.dtype()),
    }
}

fn complex_mul_f32(a: Complex32, b: Complex32) -> Complex32 {
    if a.re.is_finite() && a.im.is_finite() && b.re.is_finite() && b.im.is_finite() {
        Complex32::new(
            a.re.mul_add(b.re, -(a.im * b.im)),
            a.re.mul_add(b.im, a.im * b.re),
        )
    } else {
        a * b
    }
}

fn complex_mul_f64(a: Complex64, b: Complex64) -> Complex64 {
    if a.re.is_finite() && a.im.is_finite() && b.re.is_finite() && b.im.is_finite() {
        Complex64::new(
            a.re.mul_add(b.re, -(a.im * b.im)),
            a.re.mul_add(b.im, a.im * b.re),
        )
    } else {
        a * b
    }
}

fn complex_div_f32(a: Complex32, b: Complex32) -> Complex32 {
    if a.re.is_finite() && a.im.is_finite() && b.re.is_finite() && b.im.is_finite() {
        if b.re.abs() >= b.im.abs() {
            if b.re != 0.0 {
                let r = b.im / b.re;
                let d = b.re + b.im * r;
                if d.is_finite() && d != 0.0 {
                    return Complex32::new((a.re + a.im * r) / d, (a.im - a.re * r) / d);
                }
            }
        } else {
            let r = b.re / b.im;
            let d = b.im + b.re * r;
            if d.is_finite() && d != 0.0 {
                return Complex32::new((a.re * r + a.im) / d, (a.im * r - a.re) / d);
            }
        }
    }
    a / b
}

fn complex_div_f64(a: Complex64, b: Complex64) -> Complex64 {
    if a.re.is_finite() && a.im.is_finite() && b.re.is_finite() && b.im.is_finite() {
        if b.re.abs() >= b.im.abs() {
            if b.re != 0.0 {
                let r = b.im / b.re;
                let d = b.re + b.im * r;
                if d.is_finite() && d != 0.0 {
                    return Complex64::new((a.re + a.im * r) / d, (a.im - a.re * r) / d);
                }
            }
        } else {
            let r = b.re / b.im;
            let d = b.im + b.re * r;
            if d.is_finite() && d != 0.0 {
                return Complex64::new((a.re * r + a.im) / d, (a.im * r - a.re) / d);
            }
        }
    }
    a / b
}

fn binary_complex(
    left: &NdArrayStorage,
    right: &NdArrayStorage,
    operation: BinOp,
    dtype: DType,
) -> Result<NdArrayStorage, NdArrayValueError> {
    if !matches!(
        operation,
        BinOp::Add
            | BinOp::Subtract
            | BinOp::Multiply
            | BinOp::TrueDivide
            | BinOp::Power
            | BinOp::Maximum
            | BinOp::Minimum
    ) {
        return Err(NdArrayValueError::UnsupportedOperation {
            operation: operation.name(),
            dtype,
        });
    }
    let apply_c64 = |left: Complex32, right: Complex32| -> Complex32 {
        match operation {
            BinOp::Add => left + right,
            BinOp::Subtract => left - right,
            BinOp::Multiply => complex_mul_f32(left, right),
            BinOp::TrueDivide => complex_div_f32(left, right),
            BinOp::Power => left.powc(right),
            BinOp::Maximum => {
                if if left.re == right.re {
                    left.im > right.im
                } else {
                    left.re > right.re
                } {
                    left
                } else {
                    right
                }
            }
            BinOp::Minimum => {
                if if left.re == right.re {
                    left.im < right.im
                } else {
                    left.re < right.re
                } {
                    left
                } else {
                    right
                }
            }
            _ => unreachable!("validated complex operation"),
        }
    };
    let apply_c128 = |left: Complex64, right: Complex64| -> Complex64 {
        match operation {
            BinOp::Add => left + right,
            BinOp::Subtract => left - right,
            BinOp::Multiply => complex_mul_f64(left, right),
            BinOp::TrueDivide => complex_div_f64(left, right),
            BinOp::Power => left.powc(right),
            BinOp::Maximum => {
                if if left.re == right.re {
                    left.im > right.im
                } else {
                    left.re > right.re
                } {
                    left
                } else {
                    right
                }
            }
            BinOp::Minimum => {
                if if left.re == right.re {
                    left.im < right.im
                } else {
                    left.re < right.re
                } {
                    left
                } else {
                    right
                }
            }
            _ => unreachable!("validated complex operation"),
        }
    };
    if dtype == DType::Complex64
        && let (NdArrayStorage::C64(lv), NdArrayStorage::C64(rv)) = (left, right)
    {
        let lv = Array1::from_vec(lv.clone());
        let rv = Array1::from_vec(rv.clone());
        let out = Zip::from(&lv).and(&rv).map_collect(|&a, &b| apply_c64(a, b));
        return Ok(NdArrayStorage::C64(out.to_vec()));
    }
    if dtype == DType::Complex128
        && let (NdArrayStorage::C128(lv), NdArrayStorage::C128(rv)) = (left, right)
    {
        let lv = Array1::from_vec(lv.clone());
        let rv = Array1::from_vec(rv.clone());
        let out = Zip::from(&lv).and(&rv).map_collect(|&a, &b| apply_c128(a, b));
        return Ok(NdArrayStorage::C128(out.to_vec()));
    }
    let lv = Array1::from_vec(complex_values(left));
    let rv = Array1::from_vec(complex_values(right));
    let out = Zip::from(&lv)
        .and(&rv)
        .map_collect(|&a, &b| {
            let value = apply_c128(a, b);
            Num::C(value.re, value.im)
        });
    Ok(nums_to_storage(&out.to_vec(), dtype))
}

fn compare_storage(
    left: &NdArrayStorage,
    right: &NdArrayStorage,
    operation: BinOp,
    dtype: DType,
) -> Result<Vec<bool>, NdArrayValueError> {
    match (left, right) {
        (NdArrayStorage::F64(lv), NdArrayStorage::F64(rv)) => {
            return Ok(match operation {
                BinOp::Equal => lv.iter().zip(rv.iter()).map(|(&a, &b)| a == b).collect(),
                BinOp::NotEqual => lv.iter().zip(rv.iter()).map(|(&a, &b)| a != b).collect(),
                BinOp::Less => lv.iter().zip(rv.iter()).map(|(&a, &b)| a < b).collect(),
                BinOp::LessEqual => lv.iter().zip(rv.iter()).map(|(&a, &b)| a <= b).collect(),
                BinOp::Greater => lv.iter().zip(rv.iter()).map(|(&a, &b)| a > b).collect(),
                BinOp::GreaterEqual => lv.iter().zip(rv.iter()).map(|(&a, &b)| a >= b).collect(),
                _ => unreachable!(),
            });
        }
        (NdArrayStorage::F32(lv), NdArrayStorage::F32(rv)) => {
            return Ok(match operation {
                BinOp::Equal => lv.iter().zip(rv.iter()).map(|(&a, &b)| a == b).collect(),
                BinOp::NotEqual => lv.iter().zip(rv.iter()).map(|(&a, &b)| a != b).collect(),
                BinOp::Less => lv.iter().zip(rv.iter()).map(|(&a, &b)| a < b).collect(),
                BinOp::LessEqual => lv.iter().zip(rv.iter()).map(|(&a, &b)| a <= b).collect(),
                BinOp::Greater => lv.iter().zip(rv.iter()).map(|(&a, &b)| a > b).collect(),
                BinOp::GreaterEqual => lv.iter().zip(rv.iter()).map(|(&a, &b)| a >= b).collect(),
                _ => unreachable!(),
            });
        }
        (NdArrayStorage::I64(lv), NdArrayStorage::I64(rv)) => {
            return Ok(match operation {
                BinOp::Equal => lv.iter().zip(rv.iter()).map(|(&a, &b)| a == b).collect(),
                BinOp::NotEqual => lv.iter().zip(rv.iter()).map(|(&a, &b)| a != b).collect(),
                BinOp::Less => lv.iter().zip(rv.iter()).map(|(&a, &b)| a < b).collect(),
                BinOp::LessEqual => lv.iter().zip(rv.iter()).map(|(&a, &b)| a <= b).collect(),
                BinOp::Greater => lv.iter().zip(rv.iter()).map(|(&a, &b)| a > b).collect(),
                BinOp::GreaterEqual => lv.iter().zip(rv.iter()).map(|(&a, &b)| a >= b).collect(),
                _ => unreachable!(),
            });
        }
        (NdArrayStorage::I32(lv), NdArrayStorage::I32(rv)) => {
            return Ok(match operation {
                BinOp::Equal => lv.iter().zip(rv.iter()).map(|(&a, &b)| a == b).collect(),
                BinOp::NotEqual => lv.iter().zip(rv.iter()).map(|(&a, &b)| a != b).collect(),
                BinOp::Less => lv.iter().zip(rv.iter()).map(|(&a, &b)| a < b).collect(),
                BinOp::LessEqual => lv.iter().zip(rv.iter()).map(|(&a, &b)| a <= b).collect(),
                BinOp::Greater => lv.iter().zip(rv.iter()).map(|(&a, &b)| a > b).collect(),
                BinOp::GreaterEqual => lv.iter().zip(rv.iter()).map(|(&a, &b)| a >= b).collect(),
                _ => unreachable!(),
            });
        }
        (NdArrayStorage::Bool(lv), NdArrayStorage::Bool(rv)) => {
            return Ok(match operation {
                BinOp::Equal => lv.iter().zip(rv.iter()).map(|(&a, &b)| a == b).collect(),
                BinOp::NotEqual => lv.iter().zip(rv.iter()).map(|(&a, &b)| a != b).collect(),
                BinOp::Less => lv.iter().zip(rv.iter()).map(|(&a, &b)| !a && b).collect(),
                BinOp::LessEqual => lv.iter().zip(rv.iter()).map(|(&a, &b)| a <= b).collect(),
                BinOp::Greater => lv.iter().zip(rv.iter()).map(|(&a, &b)| a && !b).collect(),
                BinOp::GreaterEqual => lv.iter().zip(rv.iter()).map(|(&a, &b)| a >= b).collect(),
                _ => unreachable!(),
            });
        }
        (NdArrayStorage::C64(lv), NdArrayStorage::C64(rv)) => {
            return Ok(lv
                .iter()
                .zip(rv.iter())
                .map(|(&a, &b)| match operation {
                    BinOp::Equal => a.re == b.re && a.im == b.im,
                    BinOp::NotEqual => a.re != b.re || a.im != b.im,
                    BinOp::Less => if a.re == b.re { a.im < b.im } else { a.re < b.re },
                    BinOp::LessEqual => if a.re == b.re { a.im <= b.im } else { a.re <= b.re },
                    BinOp::Greater => if a.re == b.re { a.im > b.im } else { a.re > b.re },
                    BinOp::GreaterEqual => if a.re == b.re { a.im >= b.im } else { a.re >= b.re },
                    _ => unreachable!(),
                })
                .collect());
        }
        (NdArrayStorage::C128(lv), NdArrayStorage::C128(rv)) => {
            return Ok(lv
                .iter()
                .zip(rv.iter())
                .map(|(&a, &b)| match operation {
                    BinOp::Equal => a.re == b.re && a.im == b.im,
                    BinOp::NotEqual => a.re != b.re || a.im != b.im,
                    BinOp::Less => if a.re == b.re { a.im < b.im } else { a.re < b.re },
                    BinOp::LessEqual => if a.re == b.re { a.im <= b.im } else { a.re <= b.re },
                    BinOp::Greater => if a.re == b.re { a.im > b.im } else { a.re > b.re },
                    BinOp::GreaterEqual => if a.re == b.re { a.im >= b.im } else { a.re >= b.re },
                    _ => unreachable!(),
                })
                .collect());
        }
        _ => {}
    }
    let same = |left: f64, right: f64| match operation {
        BinOp::Equal => left == right,
        BinOp::NotEqual => left != right,
        BinOp::Less => left < right,
        BinOp::LessEqual => left <= right,
        BinOp::Greater => left > right,
        BinOp::GreaterEqual => left >= right,
        _ => unreachable!(),
    };
    if is_complex_dtype(dtype) {
        let left_values = complex_values(left);
        let right_values = complex_values(right);
        return Ok(left_values
            .iter()
            .zip(right_values.iter())
            .map(|(a, b)| match operation {
                BinOp::Equal => a.re == b.re && a.im == b.im,
                BinOp::NotEqual => a.re != b.re || a.im != b.im,
                BinOp::Less => if a.re == b.re { a.im < b.im } else { a.re < b.re },
                BinOp::LessEqual => if a.re == b.re { a.im <= b.im } else { a.re <= b.re },
                BinOp::Greater => if a.re == b.re { a.im > b.im } else { a.re > b.re },
                BinOp::GreaterEqual => if a.re == b.re { a.im >= b.im } else { a.re >= b.re },
                _ => unreachable!(),
            })
            .collect());
    }
    if is_float_dtype(dtype) {
        let left_values = float_values(left);
        let right_values = float_values(right);
        return Ok(left_values
            .iter()
            .zip(right_values.iter())
            .map(|(left, right)| same(*left, *right))
            .collect());
    }
    let left_values = bits_to_int(left);
    let right_values = bits_to_int(right);
    let signed = is_signed_dtype(dtype);
    Ok(left_values
        .iter()
        .zip(right_values.iter())
        .map(|(left, right)| {
            let ordering = if signed {
                (*left as i128).cmp(&(*right as i128))
            } else {
                left.cmp(right)
            };
            match operation {
                BinOp::Equal => ordering.is_eq(),
                BinOp::NotEqual => ordering.is_ne(),
                BinOp::Less => ordering.is_lt(),
                BinOp::LessEqual => ordering.is_le(),
                BinOp::Greater => ordering.is_gt(),
                BinOp::GreaterEqual => ordering.is_ge(),
                _ => unreachable!(),
            }
        })
        .collect())
}
impl NdArrayValue {
    /// Source ufuncs over two arrays: promote, broadcast, then apply.
    pub fn binary(&self, other: &NdArrayValue, operation: BinOp) -> Result<Self, NdArrayValueError> {
        let shape = broadcast_shapes(&self.shape, &other.shape)?;
        let left = self.broadcast_cow(&shape)?;
        let right = other.broadcast_cow(&shape)?;
        let promoted = numpy_promote(left.dtype(), right.dtype())?;
        if operation.is_logical() {
            let is_and = operation == BinOp::LogicalAnd;
            let values: Vec<bool> = match (left.storage(), right.storage()) {
                (NdArrayStorage::Bool(lv), NdArrayStorage::Bool(rv)) => lv
                    .iter()
                    .zip(rv.iter())
                    .map(|(&a, &b)| if is_and { a && b } else { a || b })
                    .collect(),
                (NdArrayStorage::F64(lv), NdArrayStorage::F64(rv)) => lv
                    .iter()
                    .zip(rv.iter())
                    .map(|(&a, &b)| if is_and { (a != 0.0) && (b != 0.0) } else { (a != 0.0) || (b != 0.0) })
                    .collect(),
                (NdArrayStorage::F32(lv), NdArrayStorage::F32(rv)) => lv
                    .iter()
                    .zip(rv.iter())
                    .map(|(&a, &b)| if is_and { (a != 0.0) && (b != 0.0) } else { (a != 0.0) || (b != 0.0) })
                    .collect(),
                (NdArrayStorage::I64(lv), NdArrayStorage::I64(rv)) => lv
                    .iter()
                    .zip(rv.iter())
                    .map(|(&a, &b)| if is_and { (a != 0) && (b != 0) } else { (a != 0) || (b != 0) })
                    .collect(),
                (NdArrayStorage::I32(lv), NdArrayStorage::I32(rv)) => lv
                    .iter()
                    .zip(rv.iter())
                    .map(|(&a, &b)| if is_and { (a != 0) && (b != 0) } else { (a != 0) || (b != 0) })
                    .collect(),
                _ => {
                    let left_values = storage_to_nums(left.storage());
                    let right_values = storage_to_nums(right.storage());
                    left_values
                        .iter()
                        .zip(right_values.iter())
                        .map(|(left, right)| {
                            if is_and {
                                bool_value(*left) && bool_value(*right)
                            } else {
                                bool_value(*left) || bool_value(*right)
                            }
                        })
                        .collect()
                }
            };
            return Self::from_parts(shape, NdArrayStorage::Bool(values));
        }
        if operation.is_comparison() {
            let left = left.cast_cow(promoted)?;
            let right = right.cast_cow(promoted)?;
            let values = compare_storage(left.storage(), right.storage(), operation, promoted)?;
            return Self::from_parts(shape, NdArrayStorage::Bool(values));
        }
        if promoted == DType::Bool {
            let left_values = left.storage.bools();
            let right_values = right.storage.bools();
            let values: Vec<bool> = match operation {
                BinOp::Add | BinOp::LogicalOr | BinOp::BitwiseOr | BinOp::Maximum => left_values
                    .iter()
                    .zip(right_values.iter())
                    .map(|(a, b)| *a || *b)
                    .collect(),
                BinOp::Multiply | BinOp::LogicalAnd | BinOp::BitwiseAnd | BinOp::Minimum => {
                    left_values
                        .iter()
                        .zip(right_values.iter())
                        .map(|(a, b)| *a && *b)
                        .collect()
                }
                BinOp::BitwiseXor => left_values
                    .iter()
                    .zip(right_values.iter())
                    .map(|(a, b)| *a ^ *b)
                    .collect(),
                BinOp::Subtract => {
                    return Err(NdArrayValueError::Message(
                        "numpy boolean subtract, the `-` operator, is not supported, use the \
                         bitwise_xor, the `^` operator, or the logical_xor function instead."
                            .to_owned(),
                    ));
                }
                other => {
                    return Err(NdArrayValueError::UnsupportedOperation {
                        operation: other.name(),
                        dtype: DType::Bool,
                    });
                }
            };
            return Self::from_parts(shape, NdArrayStorage::Bool(values));
        }
        if operation.is_bitwise() && !is_integer_dtype(promoted) {
            return Err(NdArrayValueError::Message(format!(
                "ufunc '{}' not supported for the input types",
                operation.name()
            )));
        }
        if operation == BinOp::TrueDivide {
            let target = if is_complex_dtype(promoted) {
                promoted
            } else {
                DType::Float64
            };
            let left = left.cast_cow(target)?;
            let right = right.cast_cow(target)?;
            let storage = if is_complex_dtype(target) {
                binary_complex(left.storage(), right.storage(), operation, target)?
            } else {
                binary_floats(left.storage(), right.storage(), operation, target)?
            };
            return Self::from_parts(shape, storage);
        }
        let left = left.cast_cow(promoted)?;
        let right = right.cast_cow(promoted)?;
        let storage = if promoted == DType::Float32 || promoted == DType::Float64 {
            binary_floats(left.storage(), right.storage(), operation, promoted)?
        } else if is_complex_dtype(promoted) {
            binary_complex(left.storage(), right.storage(), operation, promoted)?
        } else {
            binary_ints(left.storage(), right.storage(), operation, promoted)?
        };
        Self::from_parts(shape, storage)
    }

    pub(super) fn broadcast_cow(&self, shape: &[usize]) -> Result<Cow<'_, Self>, NdArrayValueError> {
        if self.shape == shape {
            return Ok(Cow::Borrowed(self));
        }
        let storage = broadcast_storage(&self.storage, &self.shape, shape);
        Ok(Cow::Owned(Self::from_parts(shape.to_vec(), storage)?))
    }

    pub(super) fn cast_cow(&self, dtype: DType) -> Result<Cow<'_, Self>, NdArrayValueError> {
        check_supported(dtype)?;
        if dtype == self.dtype() {
            return Ok(Cow::Borrowed(self));
        }
        let out = cast_storage(&self.storage, dtype);
        Ok(Cow::Owned(Self::from_parts(self.shape.clone(), out)?))
    }

    /// Source unary ufuncs.
    pub fn unary(&self, operation: UnOp) -> Result<Self, NdArrayValueError> {
        let dtype = self.dtype();
        let shape = self.shape.clone();
        if operation == UnOp::LogicalNot {
            let values: Vec<bool> = match &self.storage {
                NdArrayStorage::Bool(v) => v.iter().map(|&b| !b).collect(),
                NdArrayStorage::F64(v) => v.iter().map(|&x| x == 0.0).collect(),
                NdArrayStorage::F32(v) => v.iter().map(|&x| x == 0.0).collect(),
                NdArrayStorage::I64(v) => v.iter().map(|&x| x == 0).collect(),
                NdArrayStorage::I32(v) => v.iter().map(|&x| x == 0).collect(),
                other => storage_to_nums(other)
                    .into_iter()
                    .map(|value| !bool_value(value))
                    .collect(),
            };
            return Self::from_parts(shape, NdArrayStorage::Bool(values));
        }
        if matches!(operation, UnOp::IsFinite | UnOp::IsInf | UnOp::IsNan) {
            let values: Vec<bool> = match &self.storage {
                NdArrayStorage::F64(v) => match operation {
                    UnOp::IsFinite => v.iter().map(|x| x.is_finite()).collect(),
                    UnOp::IsInf => v.iter().map(|x| x.is_infinite()).collect(),
                    UnOp::IsNan => v.iter().map(|x| x.is_nan()).collect(),
                    _ => unreachable!(),
                },
                NdArrayStorage::F32(v) => match operation {
                    UnOp::IsFinite => v.iter().map(|x| x.is_finite()).collect(),
                    UnOp::IsInf => v.iter().map(|x| x.is_infinite()).collect(),
                    UnOp::IsNan => v.iter().map(|x| x.is_nan()).collect(),
                    _ => unreachable!(),
                },
                NdArrayStorage::C64(v) => match operation {
                    UnOp::IsFinite => v.iter().map(|z| z.re.is_finite() && z.im.is_finite()).collect(),
                    UnOp::IsInf => v.iter().map(|z| z.re.is_infinite() || z.im.is_infinite()).collect(),
                    UnOp::IsNan => v.iter().map(|z| z.re.is_nan() || z.im.is_nan()).collect(),
                    _ => unreachable!(),
                },
                NdArrayStorage::C128(v) => match operation {
                    UnOp::IsFinite => v.iter().map(|z| z.re.is_finite() && z.im.is_finite()).collect(),
                    UnOp::IsInf => v.iter().map(|z| z.re.is_infinite() || z.im.is_infinite()).collect(),
                    UnOp::IsNan => v.iter().map(|z| z.re.is_nan() || z.im.is_nan()).collect(),
                    _ => unreachable!(),
                },
                other => vec![operation == UnOp::IsFinite; other.len()],
            };
            return Self::from_parts(shape, NdArrayStorage::Bool(values));
        }
        if dtype == DType::Bool {
            return match operation {
                UnOp::BitwiseNot => {
                    let values: Vec<bool> =
                        self.storage.bools().iter().map(|value| !*value).collect();
                    Self::from_parts(shape, NdArrayStorage::Bool(values))
                }
                UnOp::Conjugate | UnOp::Abs => Ok(self.clone()),
                UnOp::Negative => Err(NdArrayValueError::Message(
                    "numpy boolean negative, the `-` operator, is not supported, use the \
                     bitwise_xor, the `^` operator, or the logical_xor function instead."
                        .to_owned(),
                )),
                other => Err(NdArrayValueError::UnsupportedOperation {
                    operation: other.name(),
                    dtype,
                }),
            };
        }
        if is_integer_dtype(dtype) {
            if operation.is_float_math() {
                return self.cast(DType::Float64)?.unary(operation);
            }
            return self.unary_int(operation);
        }
        if is_float_dtype(dtype) {
            return self.unary_float(operation);
        }
        if is_complex_dtype(dtype) {
            return self.unary_complex(operation);
        }
        Err(NdArrayValueError::UnsupportedDtype(dtype))
    }

    fn unary_int(&self, operation: UnOp) -> Result<Self, NdArrayValueError> {
        let dtype = self.dtype();
        if !matches!(
            operation,
            UnOp::Negative
                | UnOp::Abs
                | UnOp::Sign
                | UnOp::Square
                | UnOp::BitwiseNot
                | UnOp::Conjugate
        ) {
            return Err(NdArrayValueError::UnsupportedOperation {
                operation: operation.name(),
                dtype,
            });
        }
        let signed = is_signed_dtype(dtype);
        let bits = int_bits(dtype);
        let modulus = 1u128 << bits;
        let half = 1u128 << (bits - 1);
        let out = self.as_ndarray().mapv(|value| {
            let raw = match value {
                Num::I(v) => (v as u128) % modulus,
                Num::U(v) => v % modulus,
                _ => unreachable!("integer storage contains non-integer Num"),
            };
            let signed_value = if signed && raw >= half {
                raw as i128 - modulus as i128
            } else {
                raw as i128
            };
            let result = match operation {
                UnOp::Negative => raw.wrapping_neg(),
                UnOp::Abs => {
                    if signed && signed_value < 0 {
                        (signed_value.wrapping_neg() as u128) % modulus
                    } else {
                        raw
                    }
                }
                UnOp::Sign => {
                    if signed {
                        match signed_value.cmp(&0) {
                            std::cmp::Ordering::Less => modulus.wrapping_sub(1),
                            std::cmp::Ordering::Equal => 0,
                            std::cmp::Ordering::Greater => 1,
                        }
                    } else if raw == 0 {
                        0
                    } else {
                        1
                    }
                }
                UnOp::Square => raw.wrapping_mul(raw),
                UnOp::BitwiseNot => (!raw) % modulus,
                UnOp::Conjugate => raw,
                _ => unreachable!("unsupported integer unary operation"),
            };
            let result = result % modulus;
            if signed {
                if result >= half {
                    Num::I(result as i128 - modulus as i128)
                } else {
                    Num::I(result as i128)
                }
            } else {
                Num::U(result)
            }
        });
        Ok(Self::from_ndarray(out, dtype))
    }

    fn unary_float(&self, operation: UnOp) -> Result<Self, NdArrayValueError> {
        let dtype = self.dtype();
        if !matches!(
            operation,
            UnOp::Negative
                | UnOp::Abs
                | UnOp::Sign
                | UnOp::Square
                | UnOp::Sqrt
                | UnOp::Exp
                | UnOp::Log
                | UnOp::Sin
                | UnOp::Cos
                | UnOp::Tan
                | UnOp::Floor
                | UnOp::Ceil
                | UnOp::Reciprocal
                | UnOp::Conjugate
        ) {
            return Err(NdArrayValueError::UnsupportedOperation {
                operation: operation.name(),
                dtype,
            });
        }
        let array = self.as_ndarray();
        let out = array.mapv(|value| {
            let v = num_to_f64(value);
            let result = match operation {
                UnOp::Negative => -v,
                UnOp::Abs => v.abs(),
                UnOp::Sign => numpy_float_sign(v),
                UnOp::Square => v * v,
                UnOp::Sqrt => v.sqrt(),
                UnOp::Exp => v.exp(),
                UnOp::Log => v.ln(),
                UnOp::Sin => v.sin(),
                UnOp::Cos => v.cos(),
                UnOp::Tan => v.tan(),
                UnOp::Floor => v.floor(),
                UnOp::Ceil => v.ceil(),
                UnOp::Reciprocal => 1.0 / v,
                UnOp::Conjugate => v,
                _ => unreachable!("unsupported float unary operation"),
            };
            Num::F(result)
        });
        Ok(Self::from_ndarray(out, dtype))
    }

    fn unary_complex(&self, operation: UnOp) -> Result<Self, NdArrayValueError> {
        let dtype = self.dtype();
        let real_dtype = if dtype == DType::Complex64 {
            DType::Float32
        } else {
            DType::Float64
        };
        if operation == UnOp::Abs {
            let out = self.as_ndarray().mapv(|value| {
                let Num::C(re, im) = value else {
                    unreachable!("complex storage contains non-complex Num")
                };
                Num::F((re * re + im * im).sqrt())
            });
            return Ok(Self::from_ndarray(out, real_dtype));
        }
        if !matches!(
            operation,
            UnOp::Negative
                | UnOp::Conjugate
                | UnOp::Sign
                | UnOp::Square
                | UnOp::Sqrt
                | UnOp::Exp
                | UnOp::Log
                | UnOp::Reciprocal
        ) {
            return Err(NdArrayValueError::UnsupportedOperation {
                operation: operation.name(),
                dtype,
            });
        }
        let out = self.as_ndarray().mapv(|value| {
            let Num::C(re, im) = value else {
                unreachable!("complex storage contains non-complex Num")
            };
            let value = Complex64::new(re, im);
            let result = match operation {
                UnOp::Negative => -value,
                UnOp::Conjugate => value.conj(),
                UnOp::Sign => {
                    let norm = value.norm();
                    if norm == 0.0 {
                        Complex64::new(0.0, 0.0)
                    } else {
                        value / norm
                    }
                }
                UnOp::Square => value * value,
                UnOp::Sqrt => value.sqrt(),
                UnOp::Exp => value.exp(),
                UnOp::Log => value.ln(),
                UnOp::Reciprocal => Complex64::new(1.0, 0.0) / value,
                _ => unreachable!("unsupported complex unary operation"),
            };
            Num::C(result.re, result.im)
        });
        Ok(Self::from_ndarray(out, dtype))
    }
}

fn numpy_float_sign(value: f64) -> f64 {
    if value.is_nan() {
        f64::NAN
    } else if value > 0.0 {
        1.0
    } else if value < 0.0 {
        -1.0
    } else {
        0.0
    }
}
