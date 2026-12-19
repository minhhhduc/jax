//! Port of `jax/_src/pallas/einshape.py` (basic einshape spec validation).

pub use crate::_src::pallas::utils::cdiv;

/// Validates an `"lhs->rhs"` einshape specification contains both sides.
pub fn validate_einshape_spec(spec: &str) -> Result<(&str, &str), &'static str> {
    let mut parts = spec.split("->");
    let lhs = parts.next().map(str::trim).unwrap_or("");
    let rhs = parts.next().map(str::trim).ok_or("einshape spec missing '->'")?;
    if parts.next().is_some() {
        return Err("einshape spec must contain exactly one '->'");
    }
    if lhs.is_empty() || rhs.is_empty() {
        return Err("einshape lhs and rhs must be non-empty");
    }
    Ok((lhs, rhs))
}
