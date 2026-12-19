//! Port of `jax/_src/lax/parallel.py` (collective index/group validation helpers).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

/// Validate that every group in `axis_index_groups` has unique non-negative
/// indices strictly below `axis_size`.
pub fn validate_axis_index_groups(
    axis_size: usize,
    groups: &[Vec<usize>],
) -> Result<(), CoreIrError> {
    for group in groups {
        for (i, &idx) in group.iter().enumerate() {
            if idx >= axis_size {
                return Err(value_error(format!(
                    "axis index {idx} out of bounds for axis_size {axis_size}"
                )));
            }
            if group[i + 1..].contains(&idx) {
                return Err(value_error(format!(
                    "duplicate axis index {idx} in axis_index_groups"
                )));
            }
        }
    }
    Ok(())
}
