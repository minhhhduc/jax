//! Port of `jax/_src/pallas/cost_estimate.py` (cost rules matching upstream).

use std::ops::Add;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CostEstimate {
    pub flops: u64,
    pub transcendentals: u64,
    pub bytes_accessed: u64,
}

impl CostEstimate {
    pub fn arithmetic_intensity(&self) -> f64 {
        if self.bytes_accessed == 0 {
            0.0
        } else {
            self.flops as f64 / self.bytes_accessed as f64
        }
    }
}

impl Add for CostEstimate {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        Self {
            flops: self.flops.saturating_add(rhs.flops),
            transcendentals: self.transcendentals.saturating_add(rhs.transcendentals),
            bytes_accessed: self.bytes_accessed.saturating_add(rhs.bytes_accessed),
        }
    }
}

fn shape_numel(shape: &[usize]) -> u64 {
    shape.iter().map(|&d| d as u64).product()
}

/// Source `binary_cost_rule`: 1 FLOP per output element.
pub fn binary_cost_rule(out_shape: &[usize]) -> CostEstimate {
    CostEstimate {
        flops: shape_numel(out_shape),
        transcendentals: 0,
        bytes_accessed: 0,
    }
}

/// Source `unary_cost_rule(transcendental)`.
pub fn unary_cost_rule(in_shape: &[usize], transcendental: bool) -> CostEstimate {
    let n = shape_numel(in_shape);
    if transcendental {
        CostEstimate {
            flops: 0,
            transcendentals: n,
            bytes_accessed: 0,
        }
    } else {
        CostEstimate {
            flops: n,
            transcendentals: 0,
            bytes_accessed: 0,
        }
    }
}

/// Exact translation of `_integer_pow_cost_rule`.
pub fn integer_pow_cost_rule(in_shape: &[usize], y: i64) -> CostEstimate {
    let num_elements = shape_numel(in_shape);
    let cost_per_element = if y == 0 || y == 1 {
        0_u64
    } else {
        let abs_y = y.unsigned_abs();
        let highest_bit = (63 - abs_y.leading_zeros()) as u64;
        let bit_count = abs_y.count_ones() as u64;
        highest_bit + bit_count + u64::from(y < 0)
    };
    CostEstimate {
        flops: num_elements.saturating_mul(cost_per_element),
        transcendentals: 0,
        bytes_accessed: 0,
    }
}

/// Exact translation of `dot_general_cost_rule`.
pub fn dot_general_cost_rule(
    lhs_shape: &[usize],
    rhs_shape: &[usize],
    lhs_contracting: &[usize],
    rhs_contracting: &[usize],
    lhs_batch: &[usize],
    rhs_batch: &[usize],
) -> CostEstimate {
    assert_eq!(lhs_contracting.len(), rhs_contracting.len());
    assert_eq!(lhs_batch.len(), rhs_batch.len());

    let mut contracting_flops: u64 = 1;
    for (&ld, &rd) in lhs_contracting.iter().zip(rhs_contracting.iter()) {
        assert_eq!(lhs_shape[ld], rhs_shape[rd]);
        contracting_flops = contracting_flops.saturating_mul(lhs_shape[ld] as u64);
    }
    let mut flops = 2_u64.saturating_mul(contracting_flops);
    for (i, &dim) in lhs_shape.iter().enumerate() {
        if !lhs_contracting.contains(&i) {
            flops = flops.saturating_mul(dim as u64);
        }
    }
    for (i, &dim) in rhs_shape.iter().enumerate() {
        if !rhs_contracting.contains(&i) && !rhs_batch.contains(&i) {
            flops = flops.saturating_mul(dim as u64);
        }
    }
    CostEstimate {
        flops,
        transcendentals: 0,
        bytes_accessed: 0,
    }
}

/// Dispatches cost rules for standard JAX primitive names.
pub fn estimate_primitive_cost(
    primitive_name: &str,
    in_shapes: &[&[usize]],
    out_shapes: &[&[usize]],
) -> Option<CostEstimate> {
    match primitive_name {
        "add" | "mul" | "sub" | "div" | "min" | "max" | "or" | "and" | "xor" => {
            Some(binary_cost_rule(out_shapes.first()?))
        }
        "neg" | "floor" | "ceil" | "round" | "not" => {
            Some(unary_cost_rule(in_shapes.first()?, false))
        }
        "cos" | "cospi" | "sin" | "sinpi" | "tan" | "tanpi" | "sinh" | "cosh" | "tanh"
        | "acos" | "acospi" | "asin" | "asinpi" | "atan" | "atanpi" | "exp" | "exp2m1"
        | "log" | "log2p1" | "logistic" | "sqrt" => {
            Some(unary_cost_rule(in_shapes.first()?, true))
        }
        _ => None,
    }
}
