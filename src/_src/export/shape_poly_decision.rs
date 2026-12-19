//! Port of `jax/_src/export/shape_poly_decision.py` (symbolic dimension decision result).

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
