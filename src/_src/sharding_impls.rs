//! Concrete sharding implementations and sentinel helpers
//! (upstream `jax/_src/sharding_impls.py`).

use std::any::Any;
use std::collections::BTreeMap;

use crate::_src::core::{SourceError, SourceErrorClass};

pub use crate::_src::sharding::{NamedSharding, Sharding, SingleDeviceSharding};

/// Sentinel type representing an unspecified sharding (source `UnspecifiedValue`).
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct UnspecifiedValue;

/// Canonical unspecified-sharding sentinel (source `UNSPECIFIED`).
pub const UNSPECIFIED: UnspecifiedValue = UnspecifiedValue;

/// Return whether a sharding specification is absent or the source sentinel.
pub fn is_unspecified<T: Any>(sharding: Option<&T>) -> bool {
    sharding.is_none()
        || sharding.is_some_and(|value| (value as &dyn Any).is::<UnspecifiedValue>())
}

fn unsupported_sharding_conversion() -> SourceError {
    SourceError::new(
        SourceErrorClass::NotImplementedError,
        "Failed to convert OpSharding into a ShardingSpec. Please open a bug report!",
    )
}

/// Return major-to-minor strides for dimension sizes.
pub fn strides_for_sizes(sizes: &[usize]) -> Result<Vec<usize>, SourceError> {
    let mut strides = vec![1; sizes.len()];
    let mut stride = 1usize;
    for index in (0..sizes.len()).rev() {
        strides[index] = stride;
        stride = stride.checked_mul(sizes[index]).ok_or_else(|| {
            SourceError::new(SourceErrorClass::OverflowError, "sharding stride overflow")
        })?;
    }
    Ok(strides)
}

/// Recover super-dimensions from a flattened device assignment.
pub fn unflatten_superdims(assignment: &[usize]) -> Result<Vec<(usize, usize)>, SourceError> {
    if assignment.is_empty() || assignment[0] != 0 {
        return Err(unsupported_sharding_conversion());
    }
    let mut flat_assignment = assignment.to_vec();
    let mut dims = Vec::new();
    while flat_assignment.len() > 1 {
        let stride = flat_assignment[1];
        let mut size = 0usize;
        for (index, value) in flat_assignment.iter().copied().enumerate() {
            let expected = index.checked_mul(stride).ok_or_else(|| {
                SourceError::new(SourceErrorClass::OverflowError, "sharding assignment overflow")
            })?;
            if value != expected {
                break;
            }
            size = index + 1;
        }
        if size <= 1 {
            return Err(unsupported_sharding_conversion());
        }
        dims.push((size, stride));
        flat_assignment = flat_assignment.into_iter().step_by(size).collect();
    }
    Ok(dims)
}

/// Split recovered super-dimensions to match known named dimensions.
pub fn explode_superdims(
    sizes: &[usize],
    dims: &[(usize, usize)],
) -> Result<Vec<(usize, usize)>, SourceError> {
    let strides = strides_for_sizes(sizes)?;
    let strides_to_sizes = strides
        .iter()
        .copied()
        .zip(sizes.iter().copied())
        .collect::<BTreeMap<_, _>>();
    let mut final_dims = Vec::new();
    for &(mut size, mut stride) in dims.iter().rev() {
        let Some(mut target_size) = strides_to_sizes.get(&stride).copied() else {
            return Err(unsupported_sharding_conversion());
        };
        let mut new_dims = Vec::new();
        while size > target_size {
            if target_size <= 1 || !size.is_multiple_of(target_size) {
                return Err(unsupported_sharding_conversion());
            }
            new_dims.push((target_size, stride));
            size /= target_size;
            stride = stride.checked_mul(target_size).ok_or_else(|| {
                SourceError::new(SourceErrorClass::OverflowError, "sharding stride overflow")
            })?;
            target_size = strides_to_sizes
                .get(&stride)
                .copied()
                .ok_or_else(unsupported_sharding_conversion)?;
        }
        if size != target_size {
            return Err(unsupported_sharding_conversion());
        }
        new_dims.push((size, stride));
        final_dims.extend(new_dims.into_iter().rev());
    }
    Ok(final_dims)
}

/// Recover named mesh-axis order from a flattened permutation assignment.
pub fn unflatten_array(
    named_sizes: &[(String, usize)],
    assignment: &[usize],
) -> Result<Vec<String>, SourceError> {
    let named_sizes = named_sizes
        .iter()
        .filter(|(_, size)| *size != 1)
        .cloned()
        .collect::<Vec<_>>();
    let sizes = named_sizes.iter().map(|(_, size)| *size).collect::<Vec<_>>();
    let strides = strides_for_sizes(&sizes)?;
    let dims = explode_superdims(&sizes, &unflatten_superdims(assignment)?)?;
    let dim_to_name = strides
        .into_iter()
        .zip(named_sizes)
        .map(|(stride, (name, size))| ((size, stride), name))
        .collect::<BTreeMap<_, _>>();
    dims.into_iter()
        .map(|dim| {
            dim_to_name
                .get(&dim)
                .cloned()
                .ok_or_else(unsupported_sharding_conversion)
        })
        .collect()
}

/// Convert a source slice with no explicit step to its `(start, stop)` pair.
pub fn _slice_as_tuple(
    start: Option<isize>,
    stop: Option<isize>,
    step: Option<isize>,
) -> Result<(Option<isize>, Option<isize>), SourceError> {
    if step.is_some() {
        return Err(SourceError::new(SourceErrorClass::AssertionError, ""));
    }
    Ok((start, stop))
}
