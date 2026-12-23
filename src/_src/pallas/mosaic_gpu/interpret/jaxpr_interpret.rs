//! Source translation of `jax/_src/pallas/mosaic_gpu/interpret/jaxpr_interpret.py`
//! (`validate_gpu_memory_space`).

use std::collections::BTreeMap;

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DeviceInfo {
    pub axis_indices: BTreeMap<String, usize>,
    pub axis_sizes: BTreeMap<String, usize>,
}

impl DeviceInfo {
    pub fn new(
        axis_sizes: BTreeMap<String, usize>,
        axis_indices: BTreeMap<String, usize>,
    ) -> Result<Self, CoreIrError> {
        for (axis, &size) in &axis_sizes {
            if size == 0 {
                return Err(CoreIrError::Source(SourceError::new(
                    SourceErrorClass::ValueError,
                    format!("Axis `{axis}` must have a positive size"),
                )));
            }
            if axis_indices.get(axis).copied().unwrap_or(size) >= size {
                return Err(CoreIrError::Source(SourceError::new(
                    SourceErrorClass::ValueError,
                    format!("Axis index for `{axis}` is out of bounds"),
                )));
            }
        }
        Ok(Self {
            axis_indices,
            axis_sizes,
        })
    }

    pub fn device_id(&self) -> Result<usize, CoreIrError> {
        let mut result = 0usize;
        for (axis, &size) in &self.axis_sizes {
            result = result
                .checked_mul(size)
                .and_then(|value| value.checked_add(*self.axis_indices.get(axis).unwrap_or(&0)))
                .ok_or_else(|| {
                    CoreIrError::Source(SourceError::new(
                        SourceErrorClass::ValueError,
                        "logical device id exceeds usize",
                    ))
                })?;
        }
        Ok(result)
    }

    pub fn num_devices(&self) -> Result<usize, CoreIrError> {
        self.axis_sizes.values().try_fold(1usize, |product, size| {
            product.checked_mul(*size).ok_or_else(|| {
                CoreIrError::Source(SourceError::new(
                    SourceErrorClass::ValueError,
                    "number of devices exceeds usize",
                ))
            })
        })
    }
}

/// Matches `_raise_if_unsupported_memory_space`.
pub fn validate_gpu_memory_space(space: Option<&str>) -> Result<(), CoreIrError> {
    match space {
        None | Some("gmem" | "smem" | "tmem" | "regs") => Ok(()),
        Some(other) => Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::NotImplementedError,
            format!("Unsupported memory space: {other}"),
        ))),
    }
}

/// Matches `_raise_if_unsupported_collective_axes` for scoped allocations.
pub fn validate_collective_allocation(
    has_explicit_thread_axis: bool,
    has_collective_cluster_axis: bool,
    thread_axis_collective: bool,
) -> Result<(), CoreIrError> {
    if !has_explicit_thread_axis {
        if has_collective_cluster_axis || thread_axis_collective {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                "Requesting collective allocations, but no explicit thread axis specified.",
            )));
        }
        return Ok(());
    }
    if has_collective_cluster_axis {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "Collective allocations along cluster axes are not supported.",
        )));
    }
    if !thread_axis_collective {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "Scoped allocation must have the thread axis in its collective axes.",
        )));
    }
    Ok(())
}

pub fn get_num_threads_sharing_collective_allocation(
    axes_dims: &[usize],
    is_last_thread_axis_collective: bool,
) -> Result<usize, CoreIrError> {
    if !is_last_thread_axis_collective {
        return Ok(1);
    }
    axes_dims.last().copied().ok_or_else(|| {
        CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "thread cluster shape must include a thread axis",
        ))
    })
}

/// Resolves collective axis names to the boolean tuple consumed by the
/// interpreter contract.
pub fn resolve_collective_axes(
    axis_names: &[String],
    collective_axes: &[String],
) -> Result<Vec<bool>, CoreIrError> {
    for axis in collective_axes {
        if !axis_names.iter().any(|name| name == axis) {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                format!("Collective axis `{axis}` not found among axes `{axis_names:?}`"),
            )));
        }
    }
    Ok(axis_names
        .iter()
        .map(|axis| collective_axes.iter().any(|name| name == axis))
        .collect())
}
