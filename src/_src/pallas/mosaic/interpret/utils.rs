//! Source translation of `jax/_src/pallas/mosaic/interpret/utils.py`
//! (thread-safe Counter, Access/SliceRange bounds checking, grid indexing).

use std::sync::Mutex;

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

pub const MODULE_NAME: &str = "utils";

/// Source `Counter` (thread-safe monotonically increasing counter).
#[derive(Debug)]
pub struct Counter {
    value: Mutex<usize>,
}

impl Counter {
    pub fn new(initial_value: usize) -> Self {
        Self {
            value: Mutex::new(initial_value),
        }
    }

    pub fn get_next(&self) -> usize {
        let mut guard = self.value.lock().unwrap_or_else(|e| e.into_inner());
        let result = *guard;
        *guard += 1;
        result
    }
}

/// Source `TPULoggingInfo`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TpuLoggingInfo {
    pub device_id: usize,
    pub local_core_id: usize,
}

impl TpuLoggingInfo {
    pub fn get_location_str(&self) -> String {
        format!("Device {}, core {}", self.device_id, self.local_core_id)
    }

    pub fn format(&self, message: &str, line_prefix: Option<&str>) -> String {
        let prefix = match line_prefix {
            None => format!("{}: ", self.get_location_str()),
            Some(p) => format!("{}: {} --", self.get_location_str(), p.trim()),
        };
        message
            .split('\n')
            .map(|l| format!("{prefix} {}", l.trim()))
            .collect::<Vec<_>>()
            .join("\n")
    }
}

/// A slice or scalar integer range entry matching `tuple[slice | int, ...]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RangeEntry {
    Index(isize),
    Slice {
        start: isize,
        stop: isize,
        step: Option<isize>,
    },
}

/// Source `Access` descriptor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Access {
    pub range: Vec<RangeEntry>,
    pub permutation: Option<Vec<usize>>,
}

impl Access {
    pub fn inverse_permutation(&self) -> Option<Vec<usize>> {
        let perm = self.permutation.as_ref()?;
        let mut inv = vec![0; perm.len()];
        for (pos, &axis) in perm.iter().enumerate() {
            inv[axis] = pos;
        }
        Some(inv)
    }

    pub fn shape(&self) -> Vec<usize> {
        let mut requested = Vec::new();
        for r in &self.range {
            if let RangeEntry::Slice { start, stop, step } = *r {
                let s = step.unwrap_or(1);
                let count = ((stop - start + s - 1) / s).max(0) as usize;
                requested.push(count);
            }
        }
        if let Some(perm) = &self.permutation {
            requested = perm.iter().map(|&axis| requested[axis]).collect();
        }
        requested
    }
}

/// Exact translation of `is_range_out_of_bounds_for_shape`.
pub fn is_range_out_of_bounds_for_shape(rnge: &[RangeEntry], shape: &[usize]) -> bool {
    assert_eq!(rnge.len(), shape.len());
    for (&d, &r) in shape.iter().zip(rnge.iter()) {
        let d = d as isize;
        match r {
            RangeEntry::Index(idx) => {
                if idx < 0 || idx >= d {
                    return true;
                }
            }
            RangeEntry::Slice { start, stop, step } => {
                assert!(start >= 0 && stop >= 0);
                match step {
                    None => {
                        if stop > d {
                            return true;
                        }
                    }
                    Some(s) => {
                        assert!(s > 0);
                        let num = (stop - start + s - 1) / s;
                        if num > 0 && start + (num - 1) * s >= d {
                            return true;
                        }
                    }
                }
            }
        }
    }
    false
}

/// Exact translation of `clip_range_to_shape`.
pub fn clip_range_to_shape(rnge: &[RangeEntry], shape: &[usize]) -> Option<Vec<RangeEntry>> {
    assert_eq!(rnge.len(), shape.len());
    let mut result = Vec::with_capacity(rnge.len());
    for (&r, &l) in rnge.iter().zip(shape.iter()) {
        let l = l as isize;
        match r {
            RangeEntry::Index(idx) => {
                if idx < 0 || idx >= l {
                    return None;
                }
                result.push(RangeEntry::Index(idx));
            }
            RangeEntry::Slice { start, stop, step } => {
                if start >= l {
                    return None;
                }
                result.push(RangeEntry::Slice {
                    start,
                    stop: stop.min(l),
                    step,
                });
            }
        }
    }
    Some(result)
}

/// Exact translation of `get_next_indices`.
pub fn get_next_indices(grid: &[usize], indices: &[usize]) -> Vec<usize> {
    let mut next = Vec::with_capacity(grid.len());
    let mut carry = true;
    for (&dim_size, &index) in grid.iter().rev().zip(indices.iter().rev()) {
        let i = if carry { index + 1 } else { index };
        carry = dim_size == i;
        next.push(if carry { 0 } else { i });
    }
    next.reverse();
    next
}

/// Exact translation of `get_indices`.
pub fn get_indices(grid: &[usize], mut loop_index: usize) -> Result<Vec<usize>, CoreIrError> {
    let mut indices = Vec::with_capacity(grid.len());
    for &dim_size in grid.iter().rev() {
        if dim_size == 0 {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ZeroDivisionError,
                "integer modulo by zero",
            )));
        }
        indices.push(loop_index % dim_size);
        loop_index /= dim_size;
    }
    indices.reverse();
    Ok(indices)
}
