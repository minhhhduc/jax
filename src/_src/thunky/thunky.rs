//! Front-end contracts for `jax/_src/thunky/thunky.py`.

use std::collections::HashSet;
use std::sync::OnceLock;

use serde_json::Value;

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::_src::dtypes::{DType, itemsize_bits};

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ThunkOptions {
    pub eager: bool,
}

/// Lazily initialized value wrapper for thunked computations.
#[derive(Debug)]
pub struct LazyThunk<T> {
    cell: OnceLock<T>,
}

impl<T> Default for LazyThunk<T> {
    fn default() -> Self {
        Self {
            cell: OnceLock::new(),
        }
    }
}

impl<T> LazyThunk<T> {
    pub const fn new() -> Self {
        Self {
            cell: OnceLock::new(),
        }
    }

    pub fn is_initialized(&self) -> bool {
        self.cell.get().is_some()
    }

    pub fn get_or_init<F: FnOnce() -> T>(&self, f: F) -> &T {
        self.cell.get_or_init(f)
    }
}

impl<T: Clone> LazyThunk<T> {
    pub fn get_cloned(&self) -> Option<T> {
        self.cell.get().cloned()
    }
}

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn not_implemented(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::NotImplementedError,
        message,
    ))
}

fn type_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::TypeError, message))
}

fn shape_nbytes(shape: &[usize], dtype: DType) -> Result<usize, CoreIrError> {
    let bits_per_element =
        itemsize_bits(dtype).map_err(|error| value_error(error.to_string()))? as usize;
    let elements = shape.iter().try_fold(1usize, |total, &dim| {
        total
            .checked_mul(dim)
            .ok_or_else(|| value_error("buffer shape is too large"))
    })?;
    let bits = elements
        .checked_mul(bits_per_element)
        .ok_or_else(|| value_error("buffer size is too large"))?;
    if bits % 8 != 0 {
        return Err(value_error(format!(
            "Buffer shape {shape:?} with dtype {dtype} has {bits} bits, which is not a whole number of bytes"
        )));
    }
    Ok(bits / 8)
}

/// `(offset_bytes, shape, dtype)` passed to a thunky native operation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SliceSpec {
    pub offset_bytes: usize,
    pub shape: Vec<usize>,
    pub dtype: DType,
}

impl SliceSpec {
    pub fn new(
        offset_bytes: usize,
        shape: impl Into<Vec<usize>>,
        dtype: DType,
    ) -> Result<Self, CoreIrError> {
        let shape = shape.into();
        shape_nbytes(&shape, dtype)?;
        Ok(Self {
            offset_bytes,
            shape,
            dtype,
        })
    }

    pub fn whole(shape: impl Into<Vec<usize>>, dtype: DType) -> Result<Self, CoreIrError> {
        Self::new(0, shape, dtype)
    }

    pub fn nbytes(&self) -> Result<usize, CoreIrError> {
        shape_nbytes(&self.shape, self.dtype)
    }
}

/// Options retained by the lightweight thunk marker used by existing callers.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct JitOptions {
    pub scratch_shapes: Vec<Vec<usize>>,
}

/// Contract descriptor for PTX launch parameters. PTX compilation/execution is
/// deliberately left to the native boundary.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PtxKernelSpec {
    pub slices: Vec<SliceSpec>,
    pub written: Vec<bool>,
    pub kernel_name: String,
    pub ptx: String,
    pub grid_dim: [usize; 3],
    pub block_dim: [usize; 3],
    pub shmem_bytes: usize,
}

/// Contract descriptor for an XLA custom call.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CustomCallSpec {
    pub target_name: String,
    pub operands: Vec<SliceSpec>,
    pub results: Vec<SliceSpec>,
    pub backend_config: Vec<(String, Value)>,
}

/// Contract descriptor for multi-stream execution.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AsyncStartSpec {
    pub stream_id: i32,
    pub stream_kind: String,
}

/// Contract descriptor for thunk-spliced JAX calls.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CallJaxSpec {
    pub inputs: Vec<SliceSpec>,
    pub outputs: Vec<SliceSpec>,
}

/// Validates the source `memzero` buffer boundary.
pub fn memzero(slice: &SliceSpec) -> Result<(), CoreIrError> {
    slice.nbytes().map(|_| ())
}

/// Validates the source `memset` 32-bit scalar and element contract.
pub fn memset(slice: &SliceSpec, _value_bits: u32) -> Result<(), CoreIrError> {
    validate_memset_value(slice, DType::Uint32)
}

/// Validates the scalar dtype and destination element width used by Python's memset.
pub fn validate_memset_value(slice: &SliceSpec, value_dtype: DType) -> Result<(), CoreIrError> {
    let value_bits = itemsize_bits(value_dtype).map_err(|error| value_error(error.to_string()))?;
    if value_bits != 32 {
        return Err(not_implemented(format!(
            "thunky.memset currently only supports 32-bit scalar values, got {value_dtype}"
        )));
    }
    let element_bits =
        itemsize_bits(slice.dtype).map_err(|error| value_error(error.to_string()))?;
    if element_bits != 32 {
        return Err(not_implemented(format!(
            "thunky.memset currently only supports 32-bit element types, got {}",
            slice.dtype
        )));
    }
    Ok(())
}

/// Validates equal byte sizes for source/destination buffer copies.
pub fn copy(src: &SliceSpec, dst: &SliceSpec) -> Result<(), CoreIrError> {
    let src_bytes = src.nbytes()?;
    let dst_bytes = dst.nbytes()?;
    if src_bytes != dst_bytes {
        return Err(value_error(format!(
            "copy buffer size mismatch: {src_bytes} vs {dst_bytes}"
        )));
    }
    Ok(())
}

/// Builds the PTX descriptor after checking one write flag per buffer.
pub fn ptx_kernel(
    slices: &[SliceSpec],
    written: &[bool],
    kernel_name: impl Into<String>,
    ptx: impl Into<String>,
    grid_dim: Option<[usize; 3]>,
    block_dim: Option<[usize; 3]>,
    shmem_bytes: usize,
) -> Result<PtxKernelSpec, CoreIrError> {
    if slices.len() != written.len() {
        return Err(value_error(format!(
            "ptx_kernel written flags must match buffers: {} vs {}",
            written.len(),
            slices.len()
        )));
    }
    for slice in slices {
        slice.nbytes()?;
    }
    Ok(PtxKernelSpec {
        slices: slices.to_vec(),
        written: written.to_vec(),
        kernel_name: kernel_name.into(),
        ptx: ptx.into(),
        grid_dim: grid_dim.unwrap_or([1, 1, 1]),
        block_dim: block_dim.unwrap_or([1, 1, 1]),
        shmem_bytes,
    })
}

/// Builds the custom-call descriptor; native target dispatch is out of scope.
pub fn custom_call(
    target_name: impl Into<String>,
    operands: &[SliceSpec],
    results: &[SliceSpec],
    backend_config: Option<&[(&str, Value)]>,
) -> Result<CustomCallSpec, CoreIrError> {
    for slice in operands.iter().chain(results) {
        slice.nbytes()?;
    }
    let mut config = backend_config
        .unwrap_or_default()
        .iter()
        .map(|(key, value)| ((*key).to_owned(), value.clone()))
        .collect::<Vec<_>>();
    config.sort_by(|left, right| left.0.cmp(&right.0));
    Ok(CustomCallSpec {
        target_name: target_name.into(),
        operands: operands.to_vec(),
        results: results.to_vec(),
        backend_config: config,
    })
}

pub fn call_jax(inputs: &[SliceSpec], outputs: &[SliceSpec]) -> Result<CallJaxSpec, CoreIrError> {
    for slice in inputs.iter().chain(outputs) {
        slice.nbytes()?;
    }
    Ok(CallJaxSpec {
        inputs: inputs.to_vec(),
        outputs: outputs.to_vec(),
    })
}

/// Validates the source bool/int32 scalar used by `cond` and `switch`.
pub fn switch(index: &SliceSpec, branch_count: usize) -> Result<(), CoreIrError> {
    if !index.shape.is_empty() {
        return Err(value_error(format!(
            "cond/switch branch index buffer must have scalar shape (), got {:?}",
            index.shape
        )));
    }
    match index.dtype {
        DType::Bool if branch_count == 2 => Ok(()),
        DType::Bool => Err(value_error(format!(
            "bool predicate requires 2 branches, got {branch_count}"
        ))),
        DType::Int32 if branch_count >= 1 => Ok(()),
        DType::Int32 => Err(value_error("switch requires at least 1 branch")),
        dtype => Err(value_error(format!(
            "cond/switch branch index buffer must have dtype bool or int32, got {dtype}"
        ))),
    }
}

pub fn cond(index: &SliceSpec) -> Result<(), CoreIrError> {
    switch(index, 2)
}

/// Validates the source scalar bool condition for a while thunk.
pub fn while_loop(condition: &SliceSpec) -> Result<(), CoreIrError> {
    if condition.dtype != DType::Bool || !condition.shape.is_empty() {
        return Err(value_error(format!(
            "while_loop condition buffer must have shape () and dtype bool, got {:?} {}",
            condition.shape, condition.dtype
        )));
    }
    Ok(())
}

pub fn async_start(
    stream_id: i32,
    stream_kind: &str,
    is_communication: Option<bool>,
) -> Result<AsyncStartSpec, CoreIrError> {
    let stream_kind = match is_communication {
        Some(true) => "communication",
        Some(false) => "computation",
        None => stream_kind,
    };
    if !matches!(stream_kind, "computation" | "communication") {
        return Err(value_error(format!(
            "stream_kind must be 'computation' or 'communication', got {stream_kind:?}"
        )));
    }
    Ok(AsyncStartSpec {
        stream_id,
        stream_kind: stream_kind.to_owned(),
    })
}

pub fn async_done() {}

fn same_shape_dtype(op: &str, src: &SliceSpec, dst: &SliceSpec) -> Result<(), CoreIrError> {
    if src.shape != dst.shape || src.dtype != dst.dtype {
        return Err(value_error(format!(
            "{op} shape/dtype mismatch: {:?} {} vs {:?} {}",
            src.shape, src.dtype, dst.shape, dst.dtype
        )));
    }
    Ok(())
}

pub fn all_reduce(src: &SliceSpec, dst: &SliceSpec) -> Result<(), CoreIrError> {
    same_shape_dtype("all_reduce", src, dst)
}

pub fn all_gather(src: &SliceSpec, dst: &SliceSpec) -> Result<(), CoreIrError> {
    if src.dtype != dst.dtype {
        return Err(value_error(format!(
            "all_gather dtype mismatch: {} vs {}",
            src.dtype, dst.dtype
        )));
    }
    Ok(())
}

pub fn reduce_scatter(src: &SliceSpec, dst: &SliceSpec) -> Result<(), CoreIrError> {
    if src.dtype != dst.dtype {
        return Err(value_error(format!(
            "reduce_scatter dtype mismatch: {} vs {}",
            src.dtype, dst.dtype
        )));
    }
    Ok(())
}

pub fn all_to_all(
    srcs: &[SliceSpec],
    dsts: &[SliceSpec],
    has_split_dimension: bool,
    replica_group_size: usize,
) -> Result<(), CoreIrError> {
    let expected = if has_split_dimension {
        1
    } else {
        replica_group_size
    };
    if srcs.len() != expected || dsts.len() != expected {
        return Err(value_error(format!(
            "all_to_all requires {expected} src and dst buffers, got {} and {}",
            srcs.len(),
            dsts.len()
        )));
    }
    for (src, dst) in srcs.iter().zip(dsts) {
        if src.nbytes()? != dst.nbytes()? || src.dtype != dst.dtype {
            return Err(value_error(format!(
                "all_to_all buffer mismatch: {src:?} vs {dst:?}"
            )));
        }
    }
    Ok(())
}

pub fn collective_permute(
    src: &SliceSpec,
    dst: &SliceSpec,
    source_target_pairs: &[(usize, usize)],
    group_size: usize,
) -> Result<(), CoreIrError> {
    normalize_collective_permute_pairs(source_target_pairs, group_size)?;
    if src.nbytes()? != dst.nbytes()? || src.dtype != dst.dtype {
        return Err(value_error(format!(
            "collective_permute buffer mismatch: {src:?} vs {dst:?}"
        )));
    }
    Ok(())
}

/// Applies the source modulo-group normalization and uniqueness checks.
pub fn normalize_collective_permute_pairs(
    source_target_pairs: &[(usize, usize)],
    group_size: usize,
) -> Result<Vec<(usize, usize)>, CoreIrError> {
    if group_size == 0 {
        return Err(value_error(
            "collective_permute requires a non-empty replica group",
        ));
    }
    let pairs = source_target_pairs
        .iter()
        .map(|&(source, target)| (source % group_size, target % group_size))
        .collect::<Vec<_>>();
    let mut sources = HashSet::new();
    let mut destinations = HashSet::new();
    if pairs
        .iter()
        .any(|&(source, target)| !sources.insert(source) || !destinations.insert(target))
    {
        return Err(value_error(format!(
            "collective_permute sources and destinations must be unique, got {source_target_pairs:?}."
        )));
    }
    Ok(pairs)
}

pub fn validate_axis_index_groups(groups: Option<&[Vec<usize>]>) -> Result<(), CoreIrError> {
    let Some(groups) = groups else { return Ok(()) };
    let total: usize = groups.iter().map(Vec::len).sum();
    let expected: HashSet<usize> = (0..total).collect();
    let actual: HashSet<usize> = groups.iter().flatten().copied().collect();
    if actual != expected || actual.len() != total {
        return Err(value_error(
            "axis_index_groups must cover all indices exactly once",
        ));
    }
    Ok(())
}

/// Adds the source mesh-size check to [`validate_axis_index_groups`].
pub fn validate_axis_index_groups_for_size(
    groups: Option<&[Vec<usize>]>,
    axis_size: usize,
) -> Result<(), CoreIrError> {
    validate_axis_index_groups(groups)?;
    if let Some(groups) = groups {
        let total = groups.iter().map(Vec::len).sum::<usize>();
        if total != axis_size {
            return Err(value_error(format!(
                "axis_index_groups total size ({total}) must match axis size ({axis_size})"
            )));
        }
    }
    Ok(())
}

pub const ALLOWED_COLLECTIVE_GROUP_OPERATIONS: &[&str] = &[
    "thunky.all_reduce",
    "thunky.all_gather",
    "thunky.reduce_scatter",
    "thunky.collective_permute",
    "thunky.all_to_all",
];

pub fn collective_group(operations: &[&str]) -> Result<(), CoreIrError> {
    if let Some(operation) = operations
        .iter()
        .find(|operation| !ALLOWED_COLLECTIVE_GROUP_OPERATIONS.contains(operation))
    {
        return Err(value_error(format!(
            "thunky.collective_group can only contain collective operations ({:?}), got {operation}",
            ALLOWED_COLLECTIVE_GROUP_OPERATIONS
        )));
    }
    Ok(())
}
