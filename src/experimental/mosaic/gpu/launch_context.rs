//! Source translation of `jax/experimental/mosaic/gpu/launch_context.py`
//! (constants, TMA reduction ops, and attribute keys).

pub const TMA_DESCRIPTOR_BYTES: usize = 128;
pub const TMA_DESCRIPTOR_ALIGNMENT: usize = 64;
pub const HBM_ALIGNMENT: usize = 256;
pub const COLLECTIVE_METADATA_SIZE: usize = 4;
pub const MAX_BARRIER_SEMAPHORES: usize = 1024;
pub const MAX_COLLECTIVE_IDS: usize = 32;

pub const COLLECTIVE_ATTR: &str = "mosaic_gpu.collective_metadata_used";
pub const KERNEL_ARG_ID_ATTR: &str = "mosaic_gpu.from_kernel_arg_idx";
pub const ORIGINAL_KERNEL_ARG_ATTR: &str = "mosaic_gpu.original_kernel_arg";
pub const DEVICE_ID_ATTR: &str = "mosaic_gpu.device_id_load";
pub const USES_MULTIMEM_ATTR: &str = "mosaic_gpu.multimem_used";
pub const SYMMETRIC_MEMORY_ARGS_ATTR: &str = "mosaic_gpu.symmetric_memory_args";

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LaunchContext {
    pub grid: [usize; 3],
    /// Parameters per peer.
    pub num_params: usize,
    /// Number of peers in the mesh.
    pub num_peers: usize,
    /// Whether a barrier-semaphore parameter is used.
    pub use_barrier_semaphore: bool,
}

impl LaunchContext {
    /// Source `num_metadata_params`.
    pub fn num_metadata_params(&self) -> Result<usize, CoreIrError> {
        self.num_params
            .checked_add(self.use_barrier_semaphore as usize)
            .ok_or_else(|| overflow_error("metadata parameter count exceeds host limits"))
    }

    /// The collective-metadata entry count used by `_collective_metadata`.
    pub fn collective_metadata_entries(&self) -> Result<usize, CoreIrError> {
        get_collective_metadata_size(self.num_metadata_params()?, self.num_peers)
    }
}

/// Exact translation of `_reduction_op_to_ptx`.
pub fn reduction_op_to_ptx(reduction_op: &str) -> &str {
    let len = reduction_op.len();
    if len > 3 {
        &reduction_op[len - 3..]
    } else {
        reduction_op
    }
}

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::_src::dtypes::{DType, DTypeKind, itemsize_bits};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn overflow_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::OverflowError, message))
}

/// Source `GlobalBroadcast` / `GLOBAL_BROADCAST`: the broadcast peer marker.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GlobalBroadcast;

/// Source `CopyPartition`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CopyPartition {
    /// The copy is partitioned along `axis`.
    Partitioned {
        /// The partitioned axis.
        axis: usize,
    },
    /// The copy is replicated.
    Replicated,
}

/// Source `Rounding` (launch-context version).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rounding {
    /// Round up.
    Up,
    /// Round down.
    Down,
}

/// Source `AsyncCopyImplementation`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AsyncCopyImplementation {
    /// TMA async copies.
    Tma,
    /// cp.async copies.
    CpAsync,
}

/// Source `OOBFillMode` (discriminants preserved).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OOBFillMode {
    /// Undefined behaviour.
    Undefined,
    /// Promise in bounds.
    PromiseInBounds,
    /// Fill with zeros.
    Zeros,
}

impl OOBFillMode {
    /// The source `IntEnum` value.
    pub const fn value(self) -> u8 {
        match self {
            Self::Undefined => 0,
            Self::PromiseInBounds => 1,
            Self::Zeros => 2,
        }
    }
}

/// Source `get_collective_metadata_size`.
pub fn get_collective_metadata_size(
    num_params: usize,
    num_peers: usize,
) -> Result<usize, CoreIrError> {
    let peer_entries = num_peers
        .checked_mul(num_params)
        .ok_or_else(|| overflow_error("collective metadata size exceeds host limits"))?;
    COLLECTIVE_METADATA_SIZE
        .checked_add(peer_entries)
        .and_then(|size| size.checked_add(num_params))
        .ok_or_else(|| overflow_error("collective metadata size exceeds host limits"))
}

/// Source `_is_tma_reduction_op_supported`.
pub fn is_tma_reduction_op_supported(
    reduction_op: Option<&str>,
    dtype: DType,
) -> bool {
    let Some(reduction_op) = reduction_op else {
        return true;
    };
    match reduction_op {
        "add" => matches!(
            dtype,
            DType::Float16 | DType::Float32 | DType::Bfloat16 | DType::Int32 | DType::Int64
        ),
        "max" | "min" => matches!(dtype, DType::Float16 | DType::Bfloat16),
        "umax" | "umin" | "smax" | "smin" => {
            matches!(dtype, DType::Int32 | DType::Int64)
        }
        "inc" | "dec" => dtype == DType::Int32,
        "and" | "or" | "xor" => matches!(dtype, DType::Int32 | DType::Int64),
        _ => false,
    }
}

/// Source `_tma_dma_type`.
pub fn tma_dma_type(
    dtype: DType,
    reduction_op: Option<&str>,
) -> Result<i64, CoreIrError> {
    let signed_minmax = matches!(reduction_op, Some("smin") | Some("smax"));
    match dtype.kind() {
        DTypeKind::SignedInteger | DTypeKind::UnsignedInteger => {
            let bitwidth = itemsize_bits(dtype)
                .map_err(|error| value_error(error.to_string()))?;
            let tma_dtype = match bitwidth {
                2 | 4 | 8 => 1,
                16 => 2,
                32 => {
                    if signed_minmax {
                        9
                    } else {
                        3
                    }
                }
                64 => {
                    if signed_minmax {
                        10
                    } else {
                        4
                    }
                }
                other => {
                    return Err(value_error(format!(
                        "Unsupported integer bitwidth: {other}"
                    )));
                }
            };
            Ok(tma_dtype)
        }
        DTypeKind::Bool => Err(value_error(
            "Unsupported integer bitwidth: 1".to_owned(),
        )),
        _ => match dtype {
            DType::Float16 => Ok(5),
            DType::Float32 => Ok(6),
            DType::Bfloat16 => Ok(7),
            // Narrow floats are treated as integers.
            DType::Float8E5M2
            | DType::Float8E4M3Fn
            | DType::Float8E8M0Fnu
            | DType::Float4E2M1Fn
            | DType::Float8E5M3Fnu => Ok(1),
            _ => Err(value_error(format!("unsupported TMA dtype {dtype}"))),
        },
    }
}

/// Source `TileTransform`: tiles a suffix of the memory-ref dimensions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TileTransform {
    /// The tile shape for the trailing dimensions.
    pub tiling: Vec<usize>,
    /// Optional rounding when the dimension is not a tile multiple.
    pub rounding: Option<Rounding>,
}

impl TileTransform {
    fn validate_tiling(&self, rank: usize) -> Result<(), CoreIrError> {
        if self.tiling.len() > rank {
            return Err(value_error(format!(
                "Tiling rank {} exceeds shape rank {rank}",
                self.tiling.len()
            )));
        }
        if self.tiling.contains(&0) {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ZeroDivisionError,
                "integer division or modulo by zero",
            )));
        }
        Ok(())
    }

    /// Source `transform_gmem_shape`.
    pub fn transform_gmem_shape(
        &self,
        shape: &[usize],
    ) -> Result<Vec<usize>, CoreIrError> {
        self.validate_tiling(shape.len())?;
        let untiled_rank = shape.len();
        let tiling_rank = self.tiling.len();
        let tiled_rank = untiled_rank + tiling_rank;
        let mut shape = shape.to_vec();
        for (&tile, dim) in self.tiling.iter().rev().zip((0..untiled_rank).rev()) {
            let mut size = shape[dim];
            let tile = if size > tile {
                if !size.is_multiple_of(tile) {
                    match self.rounding {
                        None => {
                            return Err(value_error(format!(
                                "When no rounding mode is specified, dimension {dim} must have size smaller or a multiple of its tiling {tile}, but got {size}"
                            )));
                        }
                        Some(Rounding::Up) => {
                            return Err(CoreIrError::NotImplemented {
                                method: "TileTransform.transform_gmem_shape (rounding=UP)",
                            });
                        }
                        Some(Rounding::Down) => {
                            size = size / tile * tile;
                            tile
                        }
                    }
                } else {
                    tile
                }
            } else {
                size
            };
            shape[dim] = size / tile;
            shape.insert(dim + 1, tile);
        }
        let permutation: Vec<usize> = (0..untiled_rank - tiling_rank)
            .chain((untiled_rank - tiling_rank..tiled_rank).step_by(2))
            .chain((untiled_rank - tiling_rank + 1..tiled_rank).step_by(2))
            .collect();
        TransposeTransform::new(permutation)?.transform_shape(&shape)
    }

    /// Source `transform_index`.
    pub fn transform_index(&self, idx: &[usize]) -> Result<Vec<usize>, CoreIrError> {
        self.validate_tiling(idx.len())?;
        let tiling_rank = self.tiling.len();
        let mut out = idx[..idx.len() - tiling_rank].to_vec();
        out.extend(
            idx[idx.len() - tiling_rank..]
                .iter()
                .zip(&self.tiling)
                .map(|(&index, &tile)| index / tile),
        );
        out.extend(
            idx[idx.len() - tiling_rank..]
                .iter()
                .zip(&self.tiling)
                .map(|(&index, &tile)| index % tile),
        );
        Ok(out)
    }

    /// Source `transform_shape`.
    pub fn transform_shape(&self, shape: &[usize]) -> Result<Vec<usize>, CoreIrError> {
        self.validate_tiling(shape.len())?;
        let tiling_rank = self.tiling.len();
        let suffix = &shape[shape.len() - tiling_rank..];
        if tiling_rank == 0 && !shape.is_empty() {
            return Err(value_error(
                "zip() argument 1 is longer than argument 2",
            ));
        }
        match self.rounding {
            None => {
                for (&size, &tile) in suffix.iter().zip(&self.tiling) {
                    if !size.is_multiple_of(tile) {
                        return Err(value_error(format!(
                            "Expected GMEM slice shape {shape:?} suffix to be a multiple of tiling {:?}.\nIf you're using padded async copies, your slice might need to extend out of bounds of the GMEM buffer (OOB accesses will be skipped).",
                            self.tiling
                        )));
                    }
                }
            }
            Some(Rounding::Down) => {}
            Some(other) => {
                return Err(CoreIrError::NotImplemented {
                    method: match other {
                        Rounding::Up => "TileTransform.transform_shape (rounding=UP)",
                        Rounding::Down => unreachable!(),
                    },
                });
            }
        }
        let mut out = shape[..shape.len() - tiling_rank].to_vec();
        out.extend(
            suffix
                .iter()
                .zip(&self.tiling)
                .map(|(&size, &tile)| size / tile),
        );
        out.extend(&self.tiling);
        Ok(out)
    }

    /// Source `transform_strides`.
    pub fn transform_strides(&self, strides: &[usize]) -> Result<Vec<usize>, CoreIrError> {
        self.validate_tiling(strides.len())?;
        let tiling_rank = self.tiling.len();
        let mut out = strides[..strides.len() - tiling_rank].to_vec();
        let suffix = &strides[strides.len() - tiling_rank..];
        out.extend(
            suffix
                .iter()
                .zip(&self.tiling)
                .map(|(&stride, &tile)| {
                    stride
                        .checked_mul(tile)
                        .ok_or_else(|| overflow_error("tiled stride exceeds usize"))
                })
                .collect::<Result<Vec<_>, _>>()?,
        );
        out.extend(suffix);
        Ok(out)
    }
}

/// Source `TransposeTransform` (launch-context version).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TransposeTransform {
    /// The permutation.
    pub permutation: Vec<usize>,
}

impl TransposeTransform {
    /// Source `__post_init__`.
    pub fn new(permutation: Vec<usize>) -> Result<Self, CoreIrError> {
        let mut unique = permutation.clone();
        unique.sort_unstable();
        unique.dedup();
        if unique.len() != permutation.len() {
            return Err(value_error("All elements of `permutation` must be unique"));
        }
        Ok(Self { permutation })
    }

    fn gather(&self, values: &[usize]) -> Result<Vec<usize>, CoreIrError> {
        self.permutation
            .iter()
            .map(|&index| {
                values.get(index).copied().ok_or_else(|| {
                    CoreIrError::Source(SourceError::new(
                        SourceErrorClass::IndexError,
                        "tuple index out of range",
                    ))
                })
            })
            .collect()
    }

    /// Source `transform_shape`.
    pub fn transform_shape(&self, shape: &[usize]) -> Result<Vec<usize>, CoreIrError> {
        self.gather(shape)
    }

    /// Source `transform_strides`.
    pub fn transform_strides(&self, strides: &[usize]) -> Result<Vec<usize>, CoreIrError> {
        self.gather(strides)
    }

    /// Source `transform_index`.
    pub fn transform_index(&self, idx: &[usize]) -> Result<Vec<usize>, CoreIrError> {
        self.gather(idx)
    }

    /// Source `batch`.
    pub fn batch(&self, leading_rank: usize) -> Result<Self, CoreIrError> {
        let mut permutation: Vec<usize> = (0..leading_rank).collect();
        permutation.extend(self.permutation.iter().map(|&dim| dim + leading_rank));
        Self::new(permutation)
    }
}

/// Source `CollapseLeadingIndicesTransform`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CollapseLeadingIndicesTransform {
    /// The leading strides.
    pub strides: Vec<usize>,
}

impl CollapseLeadingIndicesTransform {
    /// Source `common_stride`.
    pub fn common_stride(&self) -> usize {
        self.strides
            .iter()
            .copied()
            .reduce(|left, right| gcd(left, right))
            .unwrap_or(0)
    }

    /// Source `transform_index` over static indices.
    pub fn transform_index(&self, idx: &[usize]) -> Vec<usize> {
        let common = self.common_stride();
        let mut flat = 0usize;
        for (&index, &stride) in idx.iter().zip(&self.strides) {
            flat += index * (stride / common);
        }
        let mut out = vec![flat];
        out.extend(&idx[self.strides.len()..]);
        out
    }

    /// Source `transform_shape`.
    pub fn transform_shape(&self, shape: &[usize]) -> Result<Vec<usize>, CoreIrError> {
        if shape[..self.strides.len()].iter().any(|&size| size != 1) {
            return Err(value_error("Expected leading indices to be squeezed"));
        }
        let mut out = vec![1];
        out.extend(&shape[self.strides.len()..]);
        Ok(out)
    }

    /// Source `transform_strides`.
    pub fn transform_strides(&self, strides: &[usize]) -> Vec<usize> {
        let mut out = vec![self.common_stride()];
        out.extend(&strides[self.strides.len()..]);
        out
    }

    /// Source `transform_gmem_shape` (unused in the source).
    pub fn transform_gmem_shape(&self) -> CoreIrError {
        CoreIrError::NotImplemented {
            method: "CollapseLeadingIndicesTransform.transform_gmem_shape",
        }
    }
}

fn gcd(left: usize, right: usize) -> usize {
    let mut left = left;
    let mut right = right;
    while right != 0 {
        let remainder = left % right;
        left = right;
        right = remainder;
    }
    left
}

/// Source `DropUnitDimsTransform`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DropUnitDimsTransform {
    /// The unit-dimension positions.
    pub unit_dims: Vec<usize>,
}

impl DropUnitDimsTransform {
    /// Source `transform_index`.
    pub fn transform_index(&self, idx: &[usize]) -> Vec<usize> {
        idx.iter()
            .enumerate()
            .filter(|(index, _)| !self.unit_dims.contains(index))
            .map(|(_, &value)| value)
            .collect()
    }

    /// Source `transform_shape`.
    pub fn transform_shape(&self, shape: &[usize]) -> Result<Vec<usize>, CoreIrError> {
        for &dim in &self.unit_dims {
            if shape[dim] != 1 {
                return Err(value_error(format!(
                    "Expected dimension {dim} to have size 1 in shape {shape:?}, but got {}",
                    shape[dim]
                )));
            }
        }
        Ok(shape
            .iter()
            .enumerate()
            .filter(|(index, _)| !self.unit_dims.contains(index))
            .map(|(_, &size)| size)
            .collect())
    }

    /// Source `transform_strides`.
    pub fn transform_strides(&self, strides: &[usize]) -> Vec<usize> {
        strides
            .iter()
            .enumerate()
            .filter(|(index, _)| !self.unit_dims.contains(index))
            .map(|(_, &stride)| stride)
            .collect()
    }
}

/// Source `SubBytePackingTransform`: packs sub-byte elements into bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SubBytePackingTransform {
    /// The element bitwidth (1, 2 or 4).
    pub bitwidth: usize,
}

impl SubBytePackingTransform {
    /// Source `__post_init__`.
    pub fn new(bitwidth: usize) -> Result<Self, CoreIrError> {
        if !matches!(bitwidth, 1 | 2 | 4) {
            return Err(value_error(format!(
                "`bitwidth` must be 2 or 4, got {bitwidth}"
            )));
        }
        Ok(Self { bitwidth })
    }

    /// Source `packing`.
    pub const fn packing(self) -> usize {
        8 / self.bitwidth
    }

    /// Source `transform_gmem_shape`.
    pub fn transform_gmem_shape(
        &self,
        shape: &[usize],
    ) -> Result<Vec<usize>, CoreIrError> {
        self.transform_shape(shape)
    }

    /// Source `transform_index`.
    pub fn transform_index(&self, idx: &[usize]) -> Result<Vec<usize>, CoreIrError> {
        let packing = self.packing();
        let Some(&last) = idx.last() else {
            return Err(value_error(
                "Empty index unexpected for SubBytePackingTransform.",
            ));
        };
        if !last.is_multiple_of(packing) {
            return Err(value_error(format!(
                "Sub-byte async copies for {}-bit types require the minor-most slice base index to be statically known to be divisible by {packing}.",
                self.bitwidth
            )));
        }
        let mut out = idx[..idx.len() - 1].to_vec();
        out.push(last / packing);
        Ok(out)
    }

    /// Source `transform_shape`.
    pub fn transform_shape(&self, shape: &[usize]) -> Result<Vec<usize>, CoreIrError> {
        let packing = self.packing();
        let Some(&last) = shape.last() else {
            return Err(value_error(
                "Empty shape unexpected for SubBytePackingTransform.",
            ));
        };
        if !last.is_multiple_of(packing) {
            return Err(value_error(format!(
                "Sub-byte async copies for {}-bit types require the minor-most dimension size to be divisible by {packing}, got {last}.",
                self.bitwidth
            )));
        }
        let mut out = shape[..shape.len() - 1].to_vec();
        out.push(last / packing);
        Ok(out)
    }

    /// Source `transform_strides`.
    pub fn transform_strides(
        &self,
        strides: &[usize],
    ) -> Result<Vec<usize>, CoreIrError> {
        let packing = self.packing();
        let Some(&last) = strides.last() else {
            return Err(value_error(
                "Empty strides unexpected for SubBytePackingTransform.",
            ));
        };
        if last != 1 {
            return Err(value_error(format!(
                "Sub-byte async copies require the last stride to be contiguous (=1).Minor-most stride is {last}."
            )));
        }
        if strides[..strides.len() - 1]
            .iter()
            .any(|&stride| !stride.is_multiple_of(packing))
        {
            return Err(value_error(format!(
                "Sub-byte async copies for {}-bit types require all strides except the last one to be divisible by {packing}, got {strides:?}.",
                self.bitwidth
            )));
        }
        let mut out: Vec<usize> = strides[..strides.len() - 1]
            .iter()
            .map(|&stride| stride / packing)
            .collect();
        out.push(last);
        Ok(out)
    }

    /// Source `batch`.
    pub const fn batch(self) -> Self {
        self
    }
}

/// A native-independent memref transform contract.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MemRefTransform {
    Tile(TileTransform),
    Transpose(TransposeTransform),
    CollapseLeadingIndices(CollapseLeadingIndicesTransform),
    DropUnitDims(DropUnitDimsTransform),
    SubBytePacking(SubBytePackingTransform),
}

impl MemRefTransform {
    pub fn transform_gmem_shape(&self, shape: &[usize]) -> Result<Vec<usize>, CoreIrError> {
        match self {
            Self::Tile(transform) => transform.transform_gmem_shape(shape),
            Self::Transpose(transform) => transform.transform_shape(shape),
            Self::CollapseLeadingIndices(transform) => Err(transform.transform_gmem_shape()),
            Self::DropUnitDims(transform) => transform.transform_shape(shape),
            Self::SubBytePacking(transform) => transform.transform_shape(shape),
        }
    }

    pub fn transform_index(&self, index: &[usize]) -> Result<Vec<usize>, CoreIrError> {
        match self {
            Self::Tile(transform) => transform.transform_index(index),
            Self::Transpose(transform) => transform.transform_index(index),
            Self::CollapseLeadingIndices(transform) => Ok(transform.transform_index(index)),
            Self::DropUnitDims(transform) => Ok(transform.transform_index(index)),
            Self::SubBytePacking(transform) => transform.transform_index(index),
        }
    }

    pub fn transform_shape(&self, shape: &[usize]) -> Result<Vec<usize>, CoreIrError> {
        match self {
            Self::Tile(transform) => transform.transform_shape(shape),
            Self::Transpose(transform) => transform.transform_shape(shape),
            Self::CollapseLeadingIndices(transform) => transform.transform_shape(shape),
            Self::DropUnitDims(transform) => transform.transform_shape(shape),
            Self::SubBytePacking(transform) => transform.transform_shape(shape),
        }
    }

    pub fn transform_strides(&self, strides: &[usize]) -> Result<Vec<usize>, CoreIrError> {
        match self {
            Self::Tile(transform) => transform.transform_strides(strides),
            Self::Transpose(transform) => transform.transform_strides(strides),
            Self::CollapseLeadingIndices(transform) => Ok(transform.transform_strides(strides)),
            Self::DropUnitDims(transform) => Ok(transform.transform_strides(strides)),
            Self::SubBytePacking(transform) => transform.transform_strides(strides),
        }
    }

    pub fn batch(&self, leading_rank: usize) -> Result<Self, CoreIrError> {
        match self {
            Self::Tile(transform) => Ok(Self::Tile(transform.clone())),
            Self::Transpose(transform) => Ok(Self::Transpose(transform.batch(leading_rank)?)),
            Self::CollapseLeadingIndices(_) => Err(not_implemented(
                "CollapseLeadingIndicesTransform.batch",
            )),
            Self::DropUnitDims(_) => Err(not_implemented("DropUnitDimsTransform.batch")),
            Self::SubBytePacking(transform) => Ok(Self::SubBytePacking(*transform)),
        }
    }
}

fn not_implemented(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::NotImplementedError,
        message,
    ))
}

/// Source `Scratch`: GMEM scratch accounting for TMA descriptors.
///
/// Only the offset bookkeeping is modelled here; the lazy MLIR op creation and
/// host initialization callbacks are boundaries.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Scratch {
    /// The next free byte offset.
    pub next_offset: usize,
    /// The byte offset of each descriptor.
    pub descriptor_offsets: Vec<usize>,
    /// Whether each descriptor is prefetched.
    pub descriptor_prefetch: Vec<bool>,
}

impl Scratch {
    /// A fresh, empty scratch (source `__init__`).
    pub fn new() -> Self {
        Self::default()
    }

    /// Source `_alloc_scratch` (accounting only).
    pub fn alloc_scratch(
        &mut self,
        size: usize,
        alignment: Option<usize>,
        prefetch: bool,
    ) -> Result<usize, CoreIrError> {
        let alignment = alignment.unwrap_or(size);
        if alignment == 0 {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ZeroDivisionError,
                "integer modulo by zero",
            )));
        }
        if !self.next_offset.is_multiple_of(alignment) {
            // TODO(apaszke): Pad to match alignment
            return Err(not_implemented("GMEM scratch alignment padding"));
        }
        let alloc_base = self.next_offset;
        self.next_offset = self
            .next_offset
            .checked_add(size)
            .ok_or_else(|| overflow_error("GMEM scratch allocation exceeds usize"))?;
        self.descriptor_offsets.push(alloc_base);
        self.descriptor_prefetch.push(prefetch);
        Ok(alloc_base)
    }

    /// The scratch byte size; source `finalize_size` returns early when 0.
    pub const fn finalized_size(&self) -> usize {
        self.next_offset
    }
}
