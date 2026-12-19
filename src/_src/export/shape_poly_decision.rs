//! Port of `jax/_src/export/shape_poly_decision.py` (symbolic dimension decision result).

/// Upstream `sgn(x)` helper returning `1` for `x >= 0` and `-1` otherwise.
pub fn sgn(x: f64) -> i32 {
    if x >= 0.0 { 1 } else { -1 }
}

/// Bounds decision for a concrete constant dimension (matches `bounds_decision`).
pub fn bounds_decision_const(e: f64) -> (f64, f64) {
    (e, e)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShapeDecision {
    True,
    False,
    Unknown,
}

impl ShapeDecision {
    pub fn from_option_bool(value: Option<bool>) -> Self {
        match value {
            Some(true) => Self::True,
            Some(false) => Self::False,
            None => Self::Unknown,
        }
    }
}
