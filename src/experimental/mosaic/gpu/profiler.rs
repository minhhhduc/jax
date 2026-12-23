//! Port of `jax/experimental/mosaic/gpu/profiler.py`.
pub use crate::_src::profiler::ProfileOptions;

use std::collections::BTreeMap;

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::experimental::mosaic::gpu::utils::{WARP_SIZE, WARPGROUP_SIZE};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn overflow_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::OverflowError, message))
}

fn runtime_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::RuntimeError, message))
}

/// Source `enter`/`exit` trace tag markers.
pub const ENTER: u32 = 0;
/// Source `ProfilerSpec.EXIT` marker bit.
pub const EXIT: u32 = 1 << 31;

/// Source `ThreadSubset`: which thread subset a trace covers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThreadSubset {
    /// One warp.
    Warp,
    /// One warpgroup.
    Warpgroup,
}

impl ThreadSubset {
    /// The number of threads covered by the subset.
    pub const fn scope_size(self) -> usize {
        match self {
            Self::Warp => WARP_SIZE,
            Self::Warpgroup => WARPGROUP_SIZE,
        }
    }
}

/// Source `ProfilerSpec`: on-device profiling configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProfilerSpec {
    /// Buffer entries per scope.
    pub entries_per_warpgroup: usize,
    /// Interned trace names and their ids.
    pub interned_names: BTreeMap<String, u32>,
    /// Whether out-of-capacity events are dropped.
    pub bounds_check: bool,
    /// Where the trace is written.
    pub dump_path: String,
    /// The trace scope.
    pub trace_scope: ThreadSubset,
}

impl ProfilerSpec {
    /// Source `__init__`.
    pub fn new(
        entries_per_warpgroup: usize,
        dump_path: &str,
        trace_scope: ThreadSubset,
        bounds_check: bool,
    ) -> Self {
        let dump_path = if dump_path == "sponge" {
            std::env::var("TEST_UNDECLARED_OUTPUTS_DIR")
                .unwrap_or_else(|_| std::env::temp_dir().to_string_lossy().into_owned())
        } else {
            dump_path.to_owned()
        };
        Self {
            entries_per_warpgroup,
            interned_names: BTreeMap::new(),
            bounds_check,
            dump_path,
            trace_scope,
        }
    }

    /// Source `_num_traces`.
    pub fn num_traces(
        &self,
        grid: &[usize],
        block: &[usize],
    ) -> Result<usize, CoreIrError> {
        let scope_size = self.trace_scope.scope_size();
        let block_size = block.iter().try_fold(1usize, |size, &dim| {
            size.checked_mul(dim)
                .ok_or_else(|| overflow_error("block size exceeds usize"))
        })?;
        if !block_size.is_multiple_of(scope_size) {
            return Err(value_error(format!(
                "Block size is not a multiple of {scope_size}"
            )));
        }
        let grid_size = grid.iter().try_fold(1usize, |size, &dim| {
            size.checked_mul(dim)
                .ok_or_else(|| overflow_error("grid size exceeds usize"))
        })?;
        grid_size
            .checked_mul(block_size)
            .map(|size| size / scope_size)
            .ok_or_else(|| overflow_error("profile trace count exceeds usize"))
    }

    /// The buffer entry count for the given grid and block.
    pub fn buffer_entries(
        &self,
        grid: &[usize],
        block: &[usize],
    ) -> Result<usize, CoreIrError> {
        self.num_traces(grid, block)?
            .checked_mul(self.entries_per_warpgroup)
            .ok_or_else(|| overflow_error("profile buffer entry count exceeds usize"))
    }

    /// Source `smem_i32_elements`.
    pub fn smem_i32_elements(&self, block: &[usize]) -> Result<usize, CoreIrError> {
        let num_traces = self.num_traces(&[], block)?;
        num_traces
            .checked_mul(self.entries_per_warpgroup)
            .ok_or_else(|| overflow_error("profile shared-memory element count exceeds usize"))
    }

    /// Source `smem_bytes`.
    pub fn smem_bytes(&self, block: &[usize]) -> Result<usize, CoreIrError> {
        const BYTES_PER_ENTRY: usize = 4;
        self.smem_i32_elements(block)?
            .checked_mul(BYTES_PER_ENTRY)
            .ok_or_else(|| overflow_error("profile shared-memory size exceeds usize"))
    }

    /// Source `intern_name`.
    pub fn intern_name(&mut self, name: &str) -> Result<u32, CoreIrError> {
        if let Some(name_id) = self.interned_names.get(name) {
            return Ok(*name_id);
        }
        let name_id = u32::try_from(self.interned_names.len())
            .map_err(|_| runtime_error("Allocated too many names"))?;
        self.interned_names.insert(name.to_owned(), name_id);
        if name_id & EXIT != 0 {
            return Err(runtime_error("Allocated too many names"));
        }
        Ok(name_id)
    }

    /// Source `dump`: parses the raw buffer (numpy) and is a boundary here.
    pub fn dump_boundary() -> CoreIrError {
        CoreIrError::UnsupportedProvider {
            operation: "mosaic_gpu.ProfilerSpec.dump (buffer parsing)",
        }
    }
}
