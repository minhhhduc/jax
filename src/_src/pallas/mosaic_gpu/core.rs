//! Source translation of `jax/_src/pallas/mosaic_gpu/core.py`
//! (alignment constants and `TraceScope`).

pub const SMEM_ALIGNMENT: usize = 1024;
pub const TMEM_COL_ALIGNMENT: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TraceScope {
    Warp,
    Warpgroup,
}

impl TraceScope {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Warp => "warp",
            Self::Warpgroup => "warpgroup",
        }
    }
}

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::_src::dtypes::{DType, DTypeKind, itemsize_bits};
use crate::_src::pallas::mosaic_gpu::lowering::LoweringSemantics;

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn zero_division_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::ZeroDivisionError,
        message,
    ))
}

fn overflow_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::OverflowError, message))
}

fn not_implemented(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::NotImplementedError,
        message,
    ))
}

/// Source `DimensionSemantics`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DimensionSemantics {
    /// Dimensions may execute in any order.
    Parallel,
    /// Dimensions must execute sequentially.
    Sequential,
}

/// One index expression for [`is_trivial_index`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IndexPart {
    /// `...`
    Ellipsis,
    /// `:` (a full slice).
    Full,
    /// `slice(start, stop, step)`.
    Slice {
        /// Start (or `None`).
        start: Option<isize>,
        /// Stop (or `None`).
        stop: Option<isize>,
        /// Step (or `None`).
        step: Option<isize>,
    },
}

fn slice_selects_all(part: IndexPart, dim: usize) -> bool {
    match part {
        IndexPart::Full => true,
        IndexPart::Slice { start, stop, step } => {
            matches!(start, None | Some(0))
                && match stop {
                    None => true,
                    Some(value) => value >= 0 && value as usize == dim,
                }
                && matches!(step, None | Some(1))
        }
        IndexPart::Ellipsis => false,
    }
}

/// Source `is_trivial_index`: whether `idx` selects the entire shape.
pub fn is_trivial_index(idx: &[IndexPart], shape: &[usize]) -> bool {
    if idx.len() > 1 {
        return idx
            .iter()
            .zip(shape)
            .all(|(part, &dim)| slice_selects_all(*part, dim));
    }
    match idx.first() {
        Some(IndexPart::Ellipsis) => true,
        Some(part) => shape.len() == 1 && slice_selects_all(*part, shape[0]),
        None => false,
    }
}

/// Source `MemorySpace`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MemorySpace {
    /// Global memory.
    Gmem,
    /// Shared memory.
    Smem,
    /// Tensor memory (Blackwell).
    Tmem,
    /// Registers.
    Regs,
}

impl MemorySpace {
    /// The source enum value.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Gmem => "gmem",
            Self::Smem => "smem",
            Self::Tmem => "tmem",
            Self::Regs => "regs",
        }
    }
}

/// Source `SemaphoreType`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SemaphoreType {
    /// A regular semaphore.
    Regular,
    /// A barrier semaphore.
    Barrier,
}

impl SemaphoreType {
    /// The source enum value.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Regular => "regular",
            Self::Barrier => "barrier",
        }
    }

    /// Source `get_array_aval`/`get_ref_aval`: extended semaphore dtypes are
    /// not representable on the port's avals.
    pub fn get_array_aval(self) -> CoreIrError {
        CoreIrError::UnsupportedProvider {
            operation: "mosaic_gpu.SemaphoreType.get_array_aval (extended semaphore dtype)",
        }
    }
}

/// Source `PrimitiveSemantics`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PrimitiveSemantics {
    /// Warp-level primitive.
    Warp,
    /// Warpgroup-level primitive.
    Warpgroup,
}

/// Source `LANExWG_SEMANTICS`.
pub const LANE_X_WG_SEMANTICS: (LoweringSemantics, PrimitiveSemantics) =
    (LoweringSemantics::Lane, PrimitiveSemantics::Warpgroup);
/// Source `LANExWARP_SEMANTICS`.
pub const LANE_X_WARP_SEMANTICS: (LoweringSemantics, PrimitiveSemantics) =
    (LoweringSemantics::Lane, PrimitiveSemantics::Warp);
/// Source `WGxWG_SEMANTICS`.
pub const WG_X_WG_SEMANTICS: (LoweringSemantics, PrimitiveSemantics) =
    (LoweringSemantics::Warpgroup, PrimitiveSemantics::Warpgroup);
/// Source `WGxWARP_SEMANTICS`.
pub const WG_X_WARP_SEMANTICS: (LoweringSemantics, PrimitiveSemantics) =
    (LoweringSemantics::Warpgroup, PrimitiveSemantics::Warp);

/// Source `MAX_COLLECTIVE_IDS` from `mgpu.launch_context`.
pub const MAX_COLLECTIVE_IDS: usize = 32;

/// Source `CompilerParams`: Mosaic GPU compiler parameters.
#[derive(Clone, Debug, PartialEq)]
pub struct CompilerParams {
    /// Allow approximate math implementations.
    pub approx_math: bool,
    /// Per-grid-dimension execution semantics.
    pub dimension_semantics: Option<Vec<DimensionSemantics>>,
    /// Sequential stages active concurrently.
    pub max_concurrent_steps: usize,
    /// Skip conservative automatic barriers.
    pub unsafe_no_auto_barriers: bool,
    /// Shared memory reserved for cross-warp reductions.
    pub reduction_scratch_bytes: usize,
    /// Number of profiler events per invocation.
    pub profile_space: usize,
    /// Directory for profiling traces.
    pub profile_dir: String,
    /// Profiling trace scope.
    pub profile_trace_scope: TraceScope,
    /// Drop profiler events beyond `profile_space`.
    pub profile_bounds_check: bool,
    /// Lowering semantics.
    pub lowering_semantics: LoweringSemantics,
    /// Skip the cross-device barrier before launch.
    pub skip_device_barrier: bool,
    /// Kernel performs cross-process communication.
    pub is_multi_process: bool,
    /// Collective kernel id.
    pub collective_id: Option<usize>,
}

impl Default for CompilerParams {
    fn default() -> Self {
        Self {
            approx_math: false,
            dimension_semantics: None,
            max_concurrent_steps: 1,
            unsafe_no_auto_barriers: false,
            reduction_scratch_bytes: 128 * 4 * 4,
            profile_space: 0,
            profile_dir: String::new(),
            profile_trace_scope: TraceScope::Warpgroup,
            profile_bounds_check: false,
            lowering_semantics: LoweringSemantics::Warpgroup,
            skip_device_barrier: false,
            is_multi_process: false,
            collective_id: None,
        }
    }
}

impl CompilerParams {
    /// Source `__post_init__` validation (the port validates after
    /// construction instead of inside a dataclass initializer).
    pub fn validate(&self) -> Result<(), CoreIrError> {
        if let Some(collective_id) = self.collective_id
            && collective_id >= MAX_COLLECTIVE_IDS
        {
            return Err(value_error(format!(
                "collective_id must be in [0, {MAX_COLLECTIVE_IDS}), got {collective_id}"
            )));
        }
        if (self.profile_space != 0) != (!self.profile_dir.is_empty()) {
            return Err(value_error(
                "Either both profile_space and profile_dir must be set, or neither.",
            ));
        }
        Ok(())
    }
}

/// Source `align_to`: rounds `x` up with Python modulo semantics.
pub fn align_to(x: i64, alignment: i64) -> Result<i64, CoreIrError> {
    if alignment == 0 {
        return Err(zero_division_error("integer modulo by zero"));
    }
    // Python `%` has the sign of the divisor (`alignment`), unlike `rem_euclid`.
    let raw = x % alignment;
    let rem = if raw != 0 && (raw < 0) != (alignment < 0) {
        raw + alignment
    } else {
        raw
    };
    if rem == 0 {
        return Ok(x);
    }
    x.checked_add(alignment)
        .and_then(|aligned| aligned.checked_sub(rem))
        .ok_or_else(|| overflow_error("aligned value exceeds i64"))
}

/// A ref's shape and dtype for [`ref_group_size`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RefShape<'a> {
    /// The ref shape.
    pub shape: &'a [usize],
    /// The ref dtype.
    pub dtype: DType,
}

/// Source `_ref_group_size`: bytes used by a group of aliased SMEM refs.
fn leaf_bytes(dtype: DType, shape: &[usize]) -> Result<usize, CoreIrError> {
    let bits = itemsize_bits(dtype).map_err(|error| value_error(error.to_string()))?;
    if !matches!(
        dtype.kind(),
        DTypeKind::SignedInteger | DTypeKind::UnsignedInteger | DTypeKind::RealFloating
    ) {
        return Err(not_implemented(format!("Unsupported dtype: {dtype}")));
    }
    let elements = shape.iter().try_fold(1usize, |elements, &dim| {
        elements
            .checked_mul(dim)
            .ok_or_else(|| overflow_error("reference element count exceeds usize"))
    })?;
    let ref_bits = elements
        .checked_mul(usize::from(bits))
        .ok_or_else(|| overflow_error("reference size exceeds usize"))?;
    if ref_bits % 8 != 0 {
        return Err(value_error(format!(
            "Only byte-aligned shapes are supported. Got shape: {dtype}{shape:?}"
        )));
    }
    Ok(ref_bits / 8)
}

pub fn ref_group_size(refs: &[RefShape<'_>]) -> Result<usize, CoreIrError> {
    let mut size = 0usize;
    for reference in refs {
        let aligned = i64::try_from(size)
            .map_err(|_| overflow_error("aligned reference offset exceeds i64"))?;
        size = usize::try_from(align_to(aligned, SMEM_ALIGNMENT as i64)?)
            .map_err(|_| overflow_error("aligned reference offset exceeds usize"))?;
        size = size
            .checked_add(leaf_bytes(reference.dtype, reference.shape)?)
            .ok_or_else(|| overflow_error("reference group size exceeds usize"))?;
    }
    Ok(size)
}

/// Source `_check_no_semaphore_outputs`: needs semaphore dtypes on outputs.
pub fn check_no_semaphore_outputs() -> CoreIrError {
    CoreIrError::UnsupportedProvider {
        operation: "mosaic_gpu.check_no_semaphore_outputs (extended semaphore dtype)",
    }
}

/// Source `alloc_semaphore`: allocates a GMEM semaphore ref (needs refs).
pub fn alloc_semaphore() -> CoreIrError {
    CoreIrError::UnsupportedProvider {
        operation: "mosaic_gpu.alloc_semaphore (ref allocation)",
    }
}

/// Source `infer_tmem_layout`: needs the tcgen05 layout inference.
pub fn infer_tmem_layout() -> CoreIrError {
    CoreIrError::UnsupportedProvider {
        operation: "mosaic_gpu.infer_tmem_layout (tcgen05)",
    }
}

/// Metadata for one GPU memory ref leaf.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GPURefSpec {
    /// The ref shape.
    pub shape: Vec<usize>,
    /// The ref dtype.
    pub dtype: DType,
    /// The ref memory space.
    pub memory_space: MemorySpace,
}

/// Source `RefUnion` for SMEM aliases: the union aval and its ref groups.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RefUnion {
    /// The aliased ref groups.
    pub refs: Vec<Vec<GPURefSpec>>,
    /// The union shape (`[num_bytes]`).
    pub shape: Vec<usize>,
    /// The union dtype (`int8`).
    pub dtype: DType,
    /// The union memory space.
    pub memory_space: MemorySpace,
    /// Whether the aliased TMEM refs are collective (always `None` for SMEM).
    pub collective: Option<bool>,
}

/// Source `RefUnion.__init__` for the representable (SMEM) case.
pub fn new_ref_union(refs: &[Vec<GPURefSpec>]) -> Result<RefUnion, CoreIrError> {
    let leaves: Vec<&GPURefSpec> = refs.iter().flatten().collect();
    if leaves.is_empty() {
        return Err(value_error(
            "RefUnion requires at least one aliased reference",
        ));
    }
    let all_smem = leaves
        .iter()
        .all(|reference| reference.memory_space == MemorySpace::Smem);
    let all_tmem = leaves
        .iter()
        .all(|reference| reference.memory_space == MemorySpace::Tmem);
    if all_smem {
        let mut num_bytes = 0usize;
        for group in refs {
            let group_size = ref_group_size(
                &group
                    .iter()
                    .map(|reference| RefShape {
                        shape: &reference.shape,
                        dtype: reference.dtype,
                    })
                    .collect::<Vec<_>>(),
            )?;
            num_bytes = num_bytes.max(group_size);
        }
        return Ok(RefUnion {
            refs: refs.to_vec(),
            shape: vec![num_bytes],
            dtype: DType::Int8,
            memory_space: MemorySpace::Smem,
            collective: None,
        });
    }
    if all_tmem {
        return Err(CoreIrError::UnsupportedProvider {
            operation: "mosaic_gpu.RefUnion TMEM (TMEM layout columns)",
        });
    }
    let spaces = leaves
        .iter()
        .map(|reference| reference.memory_space.as_str())
        .collect::<Vec<_>>()
        .join(", ");
    Err(not_implemented(format!(
        "All aliased Refs must have the same memory space (SMEM or TMEM). Got [{spaces}]."
    )))
}

use crate::_src::core::{AbstractValueRef, ShapedArray};
use crate::_src::pretty_printer::{self as pp, Doc};
use crate::_src::state::types::{Transform, TransposeTransform};

fn assertion_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::AssertionError, message))
}

fn reshape(
    aval: &AbstractValueRef,
    shape: Vec<num_bigint::BigInt>,
) -> Result<AbstractValueRef, CoreIrError> {
    let comparison = aval
        .comparison()
        .ok_or_else(|| value_error("expected a shaped aval"))?;
    Ok(AbstractValueRef::new(ShapedArray::new(
        shape,
        comparison.dtype,
        comparison.weak_type,
    )))
}

fn shape_as_usizes(aval: &AbstractValueRef) -> Result<Option<Vec<usize>>, CoreIrError> {
    let Some(comparison) = aval.comparison() else {
        return Ok(None);
    };
    let shape = comparison
        .shape
        .iter()
        .map(|dim| {
            usize::try_from(dim.clone()).map_err(|_| {
                value_error(format!(
                    "Shape dimensions must be non-negative: {:?}",
                    comparison.shape
                ))
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Some(shape))
}

/// Source `TilingTransform`: splits the trailing dimensions into tiles.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TilingTransform {
    /// The tile sizes for the trailing dimensions.
    pub tiling: Vec<usize>,
}

impl Transform for TilingTransform {
    fn transform_type(&self, x: &AbstractValueRef) -> Result<AbstractValueRef, CoreIrError> {
        let Some(shape) = shape_as_usizes(x)? else {
            return Err(CoreIrError::UnsupportedProvider {
                operation: "TilingTransform.transform_type on a ref aval",
            });
        };
        if self.tiling.len() > shape.len() {
            return Err(value_error(format!(
                "Tiling rank {} exceeds shape rank {}",
                self.tiling.len(),
                shape.len()
            )));
        }
        if self.tiling.contains(&0) {
            return Err(zero_division_error("integer modulo by zero"));
        }
        let split = shape.len() - self.tiling.len();
        let tiled = &shape[split..];
        if !tiled
            .iter()
            .zip(&self.tiling)
            .all(|(dim, tile)| dim.is_multiple_of(*tile))
        {
            return Err(assertion_error(format!("({shape:?}, {:?})", self.tiling)));
        }
        let mut new_shape: Vec<num_bigint::BigInt> = shape[..split]
            .iter()
            .map(|&dim| num_bigint::BigInt::from(dim))
            .collect();
        new_shape.extend(
            tiled
                .iter()
                .zip(&self.tiling)
                .map(|(dim, tile)| num_bigint::BigInt::from(dim / tile)),
        );
        new_shape.extend(
            self.tiling
                .iter()
                .map(|&tile| num_bigint::BigInt::from(tile)),
        );
        reshape(x, new_shape)
    }

    fn undo(&self, _x: &AbstractValueRef) -> Result<Box<dyn Transform>, CoreIrError> {
        Ok(Box::new(UntilingTransform {
            tiling: self.tiling.clone(),
        }))
    }

    fn pretty_print(&self, _context: &crate::_src::core::JaxprPpContext) -> Doc {
        pp::text(format!("{{tiling={:?}}}", self.tiling), None, None, None)
    }
}

/// Source `UntilingTransform`: merges tiles back into full dimensions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UntilingTransform {
    /// The tile sizes for the trailing dimensions.
    pub tiling: Vec<usize>,
}

impl Transform for UntilingTransform {
    fn transform_type(&self, x: &AbstractValueRef) -> Result<AbstractValueRef, CoreIrError> {
        let Some(shape) = shape_as_usizes(x)? else {
            return Err(CoreIrError::UnsupportedProvider {
                operation: "UntilingTransform.transform_type on a ref aval",
            });
        };
        if self.tiling.len() > shape.len() {
            return Err(value_error(format!(
                "Tiling rank {} exceeds shape rank {}",
                self.tiling.len(),
                shape.len()
            )));
        }
        let split = shape.len() - self.tiling.len();
        if shape[split..] != self.tiling {
            return Err(assertion_error(format!("({shape:?}, {:?})", self.tiling)));
        }
        let blocks = &shape[..split];
        if self.tiling.len() > blocks.len() {
            return Err(value_error(format!(
                "Tiling rank {} exceeds untiled shape rank {}",
                self.tiling.len(),
                blocks.len()
            )));
        }
        let block_split = blocks.len() - self.tiling.len();
        let mut new_shape: Vec<num_bigint::BigInt> = blocks[..block_split]
            .iter()
            .map(|&dim| num_bigint::BigInt::from(dim))
            .collect();
        new_shape.extend(
            blocks[block_split..]
                .iter()
                .zip(&self.tiling)
                .map(|(block, tile)| {
                    num_bigint::BigInt::from(*block) * num_bigint::BigInt::from(*tile)
                }),
        );
        reshape(x, new_shape)
    }

    fn undo(&self, _x: &AbstractValueRef) -> Result<Box<dyn Transform>, CoreIrError> {
        Ok(Box::new(TilingTransform {
            tiling: self.tiling.clone(),
        }))
    }

    fn pretty_print(&self, _context: &crate::_src::core::JaxprPpContext) -> Doc {
        pp::text(format!("{{untiling={:?}}}", self.tiling), None, None, None)
    }
}

impl UntilingTransform {
    /// Source `commute_transpose`: moves a transpose before the untiling.
    pub fn commute_transpose(
        &self,
        transpose: &TransposeTransform,
    ) -> Result<(TransposeTransform, UntilingTransform), CoreIrError> {
        let perm = &transpose.permutation;
        let off = perm.len();
        let new_suffix: Vec<usize> = perm[perm.len() - self.tiling.len()..]
            .iter()
            .map(|index| index + off)
            .collect();
        let mut expected: Vec<usize> = (off..off + self.tiling.len()).collect();
        expected.sort_unstable();
        let mut suffix_sorted = new_suffix.clone();
        suffix_sorted.sort_unstable();
        if suffix_sorted != expected {
            return Err(value_error(format!(
                "Transpose cannot be moved before a tiling transform when it changes the set of tiled dimensions. (permutation: {perm:?}, tiling: {:?})",
                self.tiling
            )));
        }
        let new_tiling: Vec<usize> = new_suffix
            .iter()
            .map(|index| self.tiling[index - off])
            .collect();
        let mut new_perm = perm.clone();
        new_perm.extend(&new_suffix);
        Ok((
            TransposeTransform {
                permutation: new_perm,
            },
            UntilingTransform { tiling: new_tiling },
        ))
    }

    /// Source `commute_ndindexer`: needs the unported `NDIndexer`.
    pub fn commute_ndindexer_boundary() -> CoreIrError {
        CoreIrError::UnsupportedProvider {
            operation: "UntilingTransform.commute_ndindexer (NDIndexer)",
        }
    }
}

use std::sync::Arc;

use crate::_src::pallas::primitives::{DeviceId, DeviceIdType};
use crate::_src::state::types::TransformedRef;

/// Marker trait methods are overridden by the GPU ref transforms below.
fn ref_is_multicast(reference: &TransformedRef) -> bool {
    reference
        .transforms()
        .iter()
        .any(|transform| transform.is_multicast_ref())
}

fn ref_is_peer(reference: &TransformedRef) -> bool {
    reference
        .transforms()
        .iter()
        .any(|transform| transform.is_peer_mem_ref())
}

/// Source `PeerMemRef`: a symmetric memref on a peer device.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PeerMemRef {
    /// The peer device id.
    pub device_id: DeviceId,
    /// How to interpret the device id.
    pub device_id_type: DeviceIdType,
}

impl Transform for PeerMemRef {
    fn transform_type(&self, x: &AbstractValueRef) -> Result<AbstractValueRef, CoreIrError> {
        Ok(x.clone())
    }

    fn undo(&self, _x: &AbstractValueRef) -> Result<Box<dyn Transform>, CoreIrError> {
        Err(CoreIrError::NotImplemented { method: "undo" })
    }

    fn pretty_print(&self, _context: &crate::_src::core::JaxprPpContext) -> Doc {
        pp::text("{peer_memref}", None, None, None)
    }

    fn is_peer_mem_ref(&self) -> bool {
        true
    }
}

/// Source `MulticastRef`: a multicast reference over collective axes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MulticastRef {
    /// The collective mesh axes.
    pub collective_axes: Vec<String>,
}

impl Transform for MulticastRef {
    fn transform_type(&self, x: &AbstractValueRef) -> Result<AbstractValueRef, CoreIrError> {
        Ok(x.clone())
    }

    fn undo(&self, _x: &AbstractValueRef) -> Result<Box<dyn Transform>, CoreIrError> {
        Err(CoreIrError::NotImplemented { method: "undo" })
    }

    fn pretty_print(&self, _context: &crate::_src::core::JaxprPpContext) -> Doc {
        pp::text("{multicast_ref}", None, None, None)
    }

    fn is_multicast_ref(&self) -> bool {
        true
    }
}

/// Source `ClusterRefTransform`: a peer memref inside the cluster.
#[derive(Clone, Debug)]
pub struct ClusterRefTransform {
    /// Cluster axis names.
    pub dims: Vec<String>,
    /// Per-axis block ids.
    pub idxs: Vec<crate::_src::core::CoreIrValue>,
}

impl PartialEq for ClusterRefTransform {
    fn eq(&self, other: &Self) -> bool {
        self.dims == other.dims
            && self.idxs.len() == other.idxs.len()
            && self
                .idxs
                .iter()
                .zip(&other.idxs)
                .all(|(left, right)| std::sync::Arc::ptr_eq(left, right))
    }
}

impl ClusterRefTransform {
    /// Source `__post_init__`: the dims and ids must line up.
    pub fn new(
        dims: Vec<String>,
        idxs: Vec<crate::_src::core::CoreIrValue>,
    ) -> Result<Self, CoreIrError> {
        if dims.len() != idxs.len() {
            return Err(value_error("dims and idxs must have the same length"));
        }
        Ok(Self { dims, idxs })
    }
}

impl Transform for ClusterRefTransform {
    fn transform_type(&self, x: &AbstractValueRef) -> Result<AbstractValueRef, CoreIrError> {
        Ok(x.clone())
    }

    fn undo(&self, _x: &AbstractValueRef) -> Result<Box<dyn Transform>, CoreIrError> {
        Err(CoreIrError::NotImplemented { method: "undo" })
    }

    fn pretty_print(&self, _context: &crate::_src::core::JaxprPpContext) -> Doc {
        pp::text("{cluster_ref}", None, None, None)
    }
}

fn append_transform(
    reference: &TransformedRef,
    transform: Arc<dyn Transform>,
) -> Result<TransformedRef, CoreIrError> {
    let mut transforms = reference.transforms().to_vec();
    transforms.push(transform);
    TransformedRef::new(reference.target().clone(), transforms).map_err(CoreIrError::Source)
}

/// Source `remote_ref`: append a `PeerMemRef` transform.
pub fn remote_ref(
    reference: &TransformedRef,
    device_id: DeviceId,
    device_id_type: Option<DeviceIdType>,
) -> Result<TransformedRef, CoreIrError> {
    let device_id_type = match device_id_type {
        Some(device_id_type) => device_id_type,
        None => DeviceIdType::Mesh(Vec::new()),
    };
    let device_id = crate::_src::pallas::primitives::canonicalize_device_id(device_id)?;
    if ref_is_multicast(reference) {
        return Err(value_error(
            "Can't make a multicast reference into a peer reference.",
        ));
    }
    append_transform(
        reference,
        Arc::new(PeerMemRef {
            device_id,
            device_id_type,
        }),
    )
}

/// Source `cluster_ref`: append a `ClusterRefTransform`.
pub fn cluster_ref(
    reference: &TransformedRef,
    block_id: Vec<(String, crate::_src::core::CoreIrValue)>,
) -> Result<TransformedRef, CoreIrError> {
    let (dims, idxs): (Vec<String>, Vec<crate::_src::core::CoreIrValue>) =
        block_id.into_iter().unzip();
    let transform = ClusterRefTransform::new(dims, idxs)?;
    append_transform(reference, Arc::new(transform))
}

/// Source `multicast_ref`: append a `MulticastRef` transform.
pub fn multicast_ref(
    reference: &TransformedRef,
    collective_axes: Vec<String>,
) -> Result<TransformedRef, CoreIrError> {
    if ref_is_peer(reference) {
        return Err(value_error(
            "Can't make a peer reference into a multicast reference.",
        ));
    }
    append_transform(reference, Arc::new(MulticastRef { collective_axes }))
}

/// Source `commute_transpose_indexer`: needs the unported `NDIndexer`.
pub fn commute_transpose_indexer_boundary() -> CoreIrError {
    CoreIrError::UnsupportedProvider {
        operation: "mosaic_gpu.commute_transpose_indexer (NDIndexer)",
    }
}

/// Source `OOBFillMode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OOBFillMode {
    /// Undefined behavior for out-of-bounds accesses.
    Undefined,
    /// Promises accesses stay in bounds.
    PromiseInBounds,
    /// Fills out-of-bounds accesses with zeros.
    Zeros,
}

/// Source `SwizzleTransform`: requires the trailing dimension to match the
/// swizzle width in elements.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SwizzleTransform {
    /// Swizzle width in bytes (32, 64, or 128).
    pub swizzle: usize,
}

impl SwizzleTransform {
    /// Source `__post_init__`.
    pub fn new(swizzle: usize) -> Result<Self, CoreIrError> {
        if !matches!(swizzle, 32 | 64 | 128) {
            return Err(value_error(format!(
                "Swizzle {swizzle} is not supported. Only 32, 64 and 128 are accepted."
            )));
        }
        Ok(Self { swizzle })
    }

    /// Source `UnswizzleRef.swizzle_elems`.
    pub fn swizzle_elems(swizzle: usize, dtype: DType) -> Result<usize, CoreIrError> {
        let bits =
            usize::from(itemsize_bits(dtype).map_err(|error| value_error(error.to_string()))?);
        Ok((swizzle * 8) / bits)
    }
}

impl Transform for SwizzleTransform {
    fn transform_type(&self, x: &AbstractValueRef) -> Result<AbstractValueRef, CoreIrError> {
        let Some(shape) = shape_as_usizes(x)? else {
            return Err(CoreIrError::UnsupportedProvider {
                operation: "SwizzleTransform.transform_type on a ref aval",
            });
        };
        let comparison = x
            .comparison()
            .ok_or_else(|| value_error("expected a shaped aval"))?;
        let swizzle_elems = Self::swizzle_elems(self.swizzle, comparison.dtype)?;
        if shape.last() != Some(&swizzle_elems) {
            return Err(value_error(format!(
                "Swizzle {} requires the trailing dimension to be of size {swizzle_elems}, but got shape: {shape:?}",
                self.swizzle
            )));
        }
        Ok(x.clone())
    }

    fn undo(&self, _x: &AbstractValueRef) -> Result<Box<dyn Transform>, CoreIrError> {
        Ok(Box::new(UnswizzleRef {
            swizzle: self.swizzle,
        }))
    }

    fn pretty_print(&self, _context: &crate::_src::core::JaxprPpContext) -> Doc {
        pp::text(format!("{{swizzle({})}}", self.swizzle), None, None, None)
    }
}

/// Source `UnswizzleRef`: the inverse of [`SwizzleTransform`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnswizzleRef {
    /// Swizzle width in bytes.
    pub swizzle: usize,
}

impl UnswizzleRef {
    /// Source `swizzle_elems`.
    pub fn swizzle_elems(&self, dtype: DType) -> Result<usize, CoreIrError> {
        SwizzleTransform::swizzle_elems(self.swizzle, dtype)
    }

    /// Source `commute_transpose`: the swizzled dimension must stay last.
    pub fn commute_transpose(
        &self,
        transpose: &TransposeTransform,
    ) -> Result<TransposeTransform, CoreIrError> {
        let perm = &transpose.permutation;
        if perm.last() != Some(&(perm.len() - 1)) {
            return Err(value_error("Can't transpose the swizzled dimension."));
        }
        Ok(transpose.clone())
    }

    /// Source `commute_reshape`.
    pub fn commute_reshape(
        &self,
        aval: &AbstractValueRef,
        transform: &crate::_src::state::types::ReshapeTransform,
    ) -> Result<crate::_src::state::types::ReshapeTransform, CoreIrError> {
        let comparison = aval
            .comparison()
            .ok_or_else(|| value_error("commute_reshape needs a shaped aval"))?;
        let swizzle_elems = self.swizzle_elems(comparison.dtype)?;
        let last = comparison
            .shape
            .last()
            .ok_or_else(|| value_error("Reshape requires a non-empty shape"))
            .and_then(|dim| {
                usize::try_from(dim.clone())
                    .map_err(|_| value_error("Shape dimensions must be non-negative"))
            })?;
        if last != swizzle_elems {
            return Err(value_error(format!(
                "Reshape shape {:?} is not divisible by swizzle elements {swizzle_elems}",
                comparison.shape
            )));
        }
        Ok(transform.clone())
    }
}

impl Transform for UnswizzleRef {
    fn transform_type(&self, x: &AbstractValueRef) -> Result<AbstractValueRef, CoreIrError> {
        Ok(x.clone())
    }

    fn undo(&self, _x: &AbstractValueRef) -> Result<Box<dyn Transform>, CoreIrError> {
        Ok(Box::new(SwizzleTransform {
            swizzle: self.swizzle,
        }))
    }

    fn pretty_print(&self, _context: &crate::_src::core::JaxprPpContext) -> Doc {
        pp::text(format!("{{unswizzle({})}}", self.swizzle), None, None, None)
    }

    fn swizzle_width(&self) -> Option<usize> {
        Some(self.swizzle)
    }
}

/// Source `CollapseLeadingBatchDimensionsTransform`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CollapseLeadingBatchDimensionsTransform;

impl Transform for CollapseLeadingBatchDimensionsTransform {
    fn transform_type(&self, x: &AbstractValueRef) -> Result<AbstractValueRef, CoreIrError> {
        let Some(shape) = shape_as_usizes(x)? else {
            return Err(CoreIrError::UnsupportedProvider {
                operation: "CollapseLeadingBatchDimensionsTransform (ref aval)",
            });
        };
        if shape.len() < 2 {
            return Err(value_error(format!("Unsupported ndim: {}", shape.len())));
        }
        let batch_size = shape[..shape.len() - 2]
            .iter()
            .try_fold(1usize, |size, &dim| {
                size.checked_mul(dim)
                    .ok_or_else(|| overflow_error("batch size exceeds usize"))
            })?;
        let collapsed = batch_size
            .checked_mul(shape[shape.len() - 1])
            .ok_or_else(|| overflow_error("collapsed batch size exceeds usize"))?;
        let new_shape = vec![
            num_bigint::BigInt::from(shape[shape.len() - 2]),
            num_bigint::BigInt::from(collapsed),
        ];
        reshape(x, new_shape)
    }

    fn undo(&self, x: &AbstractValueRef) -> Result<Box<dyn Transform>, CoreIrError> {
        let Some(shape) = shape_as_usizes(x)? else {
            return Err(CoreIrError::UnsupportedProvider {
                operation: "CollapseLeadingBatchDimensionsTransform.undo (ref aval)",
            });
        };
        Ok(Box::new(ExpandLeadingBatchDimensionsTransform {
            batch_shape: shape[..shape.len().saturating_sub(2)].to_vec(),
        }))
    }

    fn pretty_print(&self, _context: &crate::_src::core::JaxprPpContext) -> Doc {
        pp::text("{collapse_leading_batch}", None, None, None)
    }
}

/// Source `ExpandLeadingBatchDimensionsTransform`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpandLeadingBatchDimensionsTransform {
    /// The leading batch shape to restore.
    pub batch_shape: Vec<usize>,
}

impl Transform for ExpandLeadingBatchDimensionsTransform {
    fn transform_type(&self, x: &AbstractValueRef) -> Result<AbstractValueRef, CoreIrError> {
        let Some(shape) = shape_as_usizes(x)? else {
            return Err(CoreIrError::UnsupportedProvider {
                operation: "ExpandLeadingBatchDimensionsTransform (ref aval)",
            });
        };
        if shape.len() != 2 {
            return Err(value_error(format!("Unsupported shape: {shape:?}")));
        }
        let batch_size = self.batch_shape.iter().try_fold(1usize, |size, &dim| {
            size.checked_mul(dim)
                .ok_or_else(|| overflow_error("batch size exceeds usize"))
        })?;
        if batch_size == 0 {
            return Err(zero_division_error("integer modulo by zero"));
        }
        if shape[1] % batch_size != 0 {
            return Err(value_error(format!(
                "Second dimension {} must be divisible by batch_size {batch_size}",
                shape[1]
            )));
        }
        let mut new_shape: Vec<num_bigint::BigInt> = self
            .batch_shape
            .iter()
            .map(|&dim| num_bigint::BigInt::from(dim))
            .collect();
        new_shape.push(num_bigint::BigInt::from(shape[0]));
        new_shape.push(num_bigint::BigInt::from(shape[1] / batch_size));
        reshape(x, new_shape)
    }

    fn undo(&self, _x: &AbstractValueRef) -> Result<Box<dyn Transform>, CoreIrError> {
        Ok(Box::new(CollapseLeadingBatchDimensionsTransform))
    }

    fn pretty_print(&self, _context: &crate::_src::core::JaxprPpContext) -> Doc {
        pp::text("{expand_leading_batch}", None, None, None)
    }
}

/// Source `IdentityTransform`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IdentityTransform;

impl Transform for IdentityTransform {
    fn transform_type(&self, x: &AbstractValueRef) -> Result<AbstractValueRef, CoreIrError> {
        Ok(x.clone())
    }

    fn undo(&self, _x: &AbstractValueRef) -> Result<Box<dyn Transform>, CoreIrError> {
        Ok(Box::new(IdentityTransform))
    }

    fn pretty_print(&self, _context: &crate::_src::core::JaxprPpContext) -> Doc {
        pp::text("{identity}", None, None, None)
    }
}

/// Source `BarrierType` metadata (its extended dtype is not representable).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BarrierType {
    /// Number of arrivals.
    pub num_arrivals: usize,
    /// Whether the barrier orders TensorCore operations.
    pub orders_tensor_core: bool,
}

impl BarrierType {
    /// Source dtype name.
    pub const fn name(&self) -> &'static str {
        "barrier"
    }
}

/// Source `ClusterBarrierType` metadata.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClusterBarrierType {
    /// Collective axes (axis name or tuple of names per entry).
    pub collective_axes: Vec<Vec<String>>,
    /// Number of arrivals.
    pub num_arrivals: usize,
    /// Whether the barrier orders TensorCore operations.
    pub orders_tensor_core: bool,
    /// Whether the leader tracks the barrier.
    pub leader_tracked: bool,
}

impl ClusterBarrierType {
    /// Source dtype name.
    pub const fn name(&self) -> &'static str {
        "cluster_barrier"
    }
}

/// Source `Barrier`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Barrier {
    /// Number of arrivals.
    pub num_arrivals: usize,
    /// Shape of the barrier array.
    pub num_barriers: Vec<usize>,
    /// Whether the barrier orders TensorCore operations.
    pub orders_tensor_core: bool,
}

impl Default for Barrier {
    fn default() -> Self {
        Self {
            num_arrivals: 1,
            num_barriers: Vec::new(),
            orders_tensor_core: false,
        }
    }
}

impl Barrier {
    /// Source `__post_init__`.
    pub fn new(
        num_arrivals: usize,
        num_barriers: Vec<usize>,
        orders_tensor_core: bool,
    ) -> Result<Self, CoreIrError> {
        if num_arrivals < 1 {
            return Err(value_error(format!(
                "Num arrivals must be at least 1, but got {num_arrivals}"
            )));
        }
        Ok(Self {
            num_arrivals,
            num_barriers,
            orders_tensor_core,
        })
    }

    /// Source `get_array_aval`.
    pub fn get_array_aval(&self) -> CoreIrError {
        value_error("Barriers are not arrays")
    }

    /// Source `get_ref_aval`: needs an extended barrier dtype.
    pub fn get_ref_aval(&self) -> CoreIrError {
        CoreIrError::UnsupportedProvider {
            operation: "mosaic_gpu.Barrier.get_ref_aval (extended barrier dtype)",
        }
    }
}

/// Source `ClusterBarrier`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClusterBarrier {
    /// Collective axes.
    pub collective_axes: Vec<Vec<String>>,
    /// Shape of the barrier array.
    pub num_barriers: Vec<usize>,
    /// Number of arrivals.
    pub num_arrivals: usize,
    /// Whether the barrier orders TensorCore operations.
    pub orders_tensor_core: bool,
    /// Whether the leader tracks the barrier.
    pub leader_tracked: bool,
}

impl ClusterBarrier {
    /// Source `__post_init__`.
    pub fn new(
        collective_axes: Vec<Vec<String>>,
        num_barriers: Vec<usize>,
        num_arrivals: usize,
        orders_tensor_core: bool,
        leader_tracked: bool,
    ) -> Result<Self, CoreIrError> {
        if num_arrivals < 1 {
            return Err(value_error(format!(
                "Num arrivals must be at least 1, but got {num_arrivals}"
            )));
        }
        Ok(Self {
            collective_axes,
            num_barriers,
            num_arrivals,
            orders_tensor_core,
            leader_tracked,
        })
    }

    /// Source `get_array_aval`.
    pub fn get_array_aval(&self) -> CoreIrError {
        value_error("Cluster barriers are not arrays")
    }

    /// Source `get_ref_aval`: needs an extended barrier dtype.
    pub fn get_ref_aval(&self) -> CoreIrError {
        CoreIrError::UnsupportedProvider {
            operation: "mosaic_gpu.ClusterBarrier.get_ref_aval (extended barrier dtype)",
        }
    }
}

/// Source GPU `BlockSpec.to_block_mapping` validation.
pub fn validate_gpu_block_spec(
    has_collective_axes: bool,
    transforms: usize,
) -> Result<(), CoreIrError> {
    if has_collective_axes {
        return Err(value_error(
            "collective_axes is not supported in pallas_call. Use plgpu.kernel with plgpu.emit_pipeline_warp_specialized instead.",
        ));
    }
    if transforms != 0 {
        return Err(assertion_error("assert not self.transforms"));
    }
    Ok(())
}

/// Source `Im2ColTransform`: a windowed view of a channels-last GMEM ref.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Im2ColTransform {
    /// Window size along each spatial dimension.
    pub window_shape: Vec<usize>,
    /// `(lo, hi)` padding along each spatial dimension.
    pub padding: Vec<(isize, isize)>,
}

impl Im2ColTransform {
    /// Source `__post_init__` validation.
    pub fn new(
        window_shape: Vec<usize>,
        padding: Vec<(isize, isize)>,
    ) -> Result<Self, CoreIrError> {
        let num_spatial = window_shape.len();
        if !matches!(num_spatial, 1 | 2 | 3) {
            return Err(value_error(format!(
                "im2col_ref requires 1, 2, or 3 spatial dimensions, got {num_spatial} ({window_shape:?})"
            )));
        }
        if padding.len() != num_spatial {
            return Err(value_error(format!(
                "Expected {num_spatial} (pad_lo, pad_hi) pairs in padding, got {}",
                padding.len()
            )));
        }
        let max_window_size = 1usize << (16 / num_spatial);
        let max_bound = (max_window_size / 2) as isize;
        for (index, (&k, &(pad_lo, pad_hi))) in window_shape.iter().zip(&padding).enumerate() {
            if k < 1 || k > max_window_size {
                return Err(value_error(format!(
                    "window_shape[{index}] must be in [1, {max_window_size}] with {num_spatial} spatial dims, got {k}"
                )));
            }
            if pad_lo < 0 || pad_hi < 0 {
                return Err(value_error(format!(
                    "padding[{index}] must be non-negative, got ({pad_lo}, {pad_hi})"
                )));
            }
            if pad_lo > max_bound {
                return Err(value_error(format!(
                    "padding[{index}][0] must be at most {max_bound} with {num_spatial} spatial dims, got {pad_lo}"
                )));
            }
            let min_pad_hi = 0isize.max(k as isize - 1 - max_bound);
            let max_pad_hi = k as isize - 2 + max_bound;
            if pad_hi < min_pad_hi || pad_hi > max_pad_hi {
                return Err(value_error(format!(
                    "padding[{index}][1] must be in [{min_pad_hi}, {max_pad_hi}] with window_shape[{index}]={k} and {num_spatial} spatial dims, got {pad_hi}"
                )));
            }
        }
        Ok(Self {
            window_shape,
            padding,
        })
    }

    /// Source `window_start_bounds`.
    pub fn window_start_bounds(&self) -> Vec<(isize, isize)> {
        self.window_shape
            .iter()
            .zip(&self.padding)
            .map(|(&k, &(pad_lo, pad_hi))| (-pad_lo, pad_hi - k as isize + 1))
            .collect()
    }

    /// Source `spatial_out_shape`.
    pub fn spatial_out_shape(&self, gmem_shape: &[usize]) -> Result<Vec<isize>, CoreIrError> {
        if gmem_shape.len() < 2 || gmem_shape.len() - 2 != self.window_shape.len() {
            return Err(value_error(format!(
                "Expected a rank-{} (N, *spatial, C) shape, got {:?}",
                self.window_shape.len() + 2,
                gmem_shape
            )));
        }
        let bounds = self.window_start_bounds();
        gmem_shape[1..gmem_shape.len() - 1]
            .iter()
            .zip(&bounds)
            .map(|(&size, &(lo, hi))| {
                let size = isize::try_from(size)
                    .map_err(|_| overflow_error("spatial dimension exceeds isize"))?;
                size.checked_add(hi)
                    .and_then(|size| size.checked_sub(lo))
                    .ok_or_else(|| overflow_error("spatial output dimension exceeds isize"))
            })
            .collect()
    }
}

impl Transform for Im2ColTransform {
    fn transform_type(&self, x: &AbstractValueRef) -> Result<AbstractValueRef, CoreIrError> {
        let Some(shape) = shape_as_usizes(x)? else {
            return Err(CoreIrError::UnsupportedProvider {
                operation: "Im2ColTransform.transform_type on a ref aval",
            });
        };
        let expected_ndim = self.window_shape.len() + 2;
        if shape.len() != expected_ndim {
            return Err(value_error(format!(
                "im2col_ref with {} spatial dims requires a rank-{expected_ndim} (N, *spatial, C) reference, got shape {shape:?}",
                self.window_shape.len()
            )));
        }
        let spatial_out = self.spatial_out_shape(&shape)?;
        for (index, &out) in spatial_out.iter().enumerate() {
            if out < 1 {
                return Err(value_error(format!(
                    "im2col_ref spatial dim {index} has non-positive output size {out} for input size {}, window size {}, and padding {:?}",
                    shape[index + 1],
                    self.window_shape[index],
                    self.padding[index]
                )));
            }
        }
        let spatial_windows = spatial_out.iter().try_fold(1usize, |windows, &out| {
            windows
                .checked_mul(
                    usize::try_from(out)
                        .map_err(|_| overflow_error("number of windows exceeds usize"))?,
                )
                .ok_or_else(|| overflow_error("number of windows exceeds usize"))
        })?;
        let num_windows = shape[0]
            .checked_mul(spatial_windows)
            .ok_or_else(|| overflow_error("number of windows exceeds usize"))?;
        let mut new_shape: Vec<num_bigint::BigInt> = Vec::with_capacity(expected_ndim);
        new_shape.push(num_bigint::BigInt::from(num_windows));
        new_shape.extend(
            self.window_shape
                .iter()
                .map(|&k| num_bigint::BigInt::from(k)),
        );
        new_shape.push(num_bigint::BigInt::from(shape[shape.len() - 1]));
        reshape(x, new_shape)
    }

    fn pretty_print(&self, _context: &crate::_src::core::JaxprPpContext) -> Doc {
        pp::text(
            format!("{{im2col({:?})}}", self.window_shape),
            None,
            None,
            None,
        )
    }
}

/// Source `im2col_ref`: validate the ref has no transforms and eagerly check
/// its shape, then append the im2col transform.
pub fn im2col_ref(
    reference: &TransformedRef,
    aval: &AbstractValueRef,
    window_shape: Vec<usize>,
    padding: Option<Vec<(isize, isize)>>,
) -> Result<TransformedRef, CoreIrError> {
    if !reference.transforms().is_empty() {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            "im2col_ref must be applied to an untransformed reference",
        )));
    }
    let padding = match padding {
        Some(padding) => padding,
        None => vec![(0, 0); window_shape.len()],
    };
    let transform = Im2ColTransform::new(window_shape, padding)?;
    transform.transform_type(aval)?;
    append_transform(reference, Arc::new(transform))
}

/// Source `ExtractAliasedRef`: bitcasts the underlying ref at an offset.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExtractAliasedRef {
    /// The extracted dtype.
    pub dtype: DType,
    /// The extracted shape.
    pub shape: Vec<usize>,
    /// Byte or column offset into the backing ref.
    pub offset: usize,
    /// Index of the aliased group within the input RefUnion.
    pub alias_group_idx: usize,
}

impl ExtractAliasedRef {
    /// Source `from_ref` for a ref with `dtype`/`shape` metadata.
    pub fn from_ref(
        dtype: DType,
        shape: Vec<usize>,
        offset: usize,
        alias_group_idx: usize,
    ) -> Self {
        Self {
            dtype,
            shape,
            offset,
            alias_group_idx,
        }
    }
}

impl Transform for ExtractAliasedRef {
    fn transform_type(&self, x: &AbstractValueRef) -> Result<AbstractValueRef, CoreIrError> {
        let Some(comparison) = x.comparison() else {
            return Err(CoreIrError::UnsupportedProvider {
                operation: "ExtractAliasedRef.transform_type on a ref aval",
            });
        };
        Ok(AbstractValueRef::new(ShapedArray::new(
            self.shape
                .iter()
                .map(|&dim| num_bigint::BigInt::from(dim))
                .collect(),
            self.dtype,
            comparison.weak_type,
        )))
    }

    fn pretty_print(&self, _context: &crate::_src::core::JaxprPpContext) -> Doc {
        pp::text(
            format!("{{extract_aliased(offset={})}}", self.offset),
            None,
            None,
            None,
        )
    }
}

/// Source `_memory_effect`: GPU memory accesses.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryEffect;

impl crate::_src::effects::Effect for MemoryEffect {}

/// Source `_memory_effect` effect value.
pub fn memory_effect() -> crate::_src::effects::EffectValue {
    static MEMORY_EFFECT: std::sync::LazyLock<crate::_src::effects::EffectValue> =
        std::sync::LazyLock::new(|| crate::_src::effects::EffectValue::new(MemoryEffect));
    MEMORY_EFFECT.clone()
}

/// Source `GPUMemoryRef` metadata (a GPU memory reference).
#[derive(Clone, Debug)]
pub struct GPUMemoryRef {
    /// The ref shape.
    pub shape: Vec<usize>,
    /// The ref dtype.
    pub dtype: DType,
    /// The ref memory space.
    pub memory_space: MemorySpace,
    /// The ref transforms.
    pub transforms: Vec<Arc<dyn Transform>>,
    /// TMEM layout columns (`None` outside TMEM).
    pub layout_cols: Option<usize>,
    /// Whether the TMEM ref is collective (`None` outside TMEM).
    pub collective: Option<bool>,
}

impl GPUMemoryRef {
    /// Source `__post_init__`: TMEM refs must carry a layout and a collective
    /// flag, and non-TMEM refs must not.
    pub fn new(
        shape: Vec<usize>,
        dtype: DType,
        memory_space: MemorySpace,
        transforms: Vec<Arc<dyn Transform>>,
        layout_cols: Option<usize>,
        collective: Option<bool>,
    ) -> Result<Self, CoreIrError> {
        let is_tmem = memory_space == MemorySpace::Tmem;
        if layout_cols.is_some() != is_tmem {
            return Err(assertion_error("(self.layout is not None) == is_tmem"));
        }
        if collective.is_some() != is_tmem {
            return Err(assertion_error("(self.collective is not None) == is_tmem"));
        }
        Ok(Self {
            shape,
            dtype,
            memory_space,
            transforms,
            layout_cols,
            collective,
        })
    }

    /// Source `get_ref_transforms`.
    pub fn get_ref_transforms(&self) -> Vec<Arc<dyn Transform>> {
        self.transforms.clone()
    }

    /// Source `get_ref_aval`: needs extended TMEM ref avals.
    pub fn get_ref_aval(&self) -> CoreIrError {
        CoreIrError::UnsupportedProvider {
            operation: "mosaic_gpu.GPUMemoryRef.get_ref_aval (ref avals)",
        }
    }
}

impl RefUnion {
    /// Source `AbstractRefUnion.layout`: TMEM-only default layout.
    pub fn layout(&self) -> Result<usize, CoreIrError> {
        if self.memory_space != MemorySpace::Tmem {
            return Err(value_error(
                "layout attribute is only defined for TMEM refs",
            ));
        }
        Err(CoreIrError::UnsupportedProvider {
            operation: "mosaic_gpu.RefUnion.layout (tmem_default_layout)",
        })
    }

    /// Source `AbstractRefUnion.collective`.
    pub fn collective(&self, leaf_collective: &[bool]) -> Result<bool, CoreIrError> {
        if self.memory_space != MemorySpace::Tmem {
            return Err(value_error(
                "collective attribute is only defined for TMEM refs",
            ));
        }
        let Some(&first) = leaf_collective.first() else {
            return Err(value_error("RefUnion requires at least one aliased ref"));
        };
        if leaf_collective.iter().any(|&flag| flag != first) {
            return Err(assertion_error(
                "assert all(ref.collective == first_ref.collective for ref in ref_leaves)",
            ));
        }
        Ok(first)
    }
}

/// One flattened aliased ref produced by [`flatten_ref_union`].
#[derive(Clone, Debug)]
pub struct FlattenedUnionRef {
    /// The leaf ref metadata.
    pub spec: GPURefSpec,
    /// The aliasing extract transform (offset and group index).
    pub extract: ExtractAliasedRef,
}

/// Source `flatten_ref_union` for the representable SMEM unions.
///
/// The source wraps each leaf in a `TransformedRef` over the union; this port
/// returns the per-leaf extract transforms, since the union's value handle is
/// not part of the metadata model.
pub fn flatten_ref_union(union: &RefUnion) -> Result<Vec<Vec<FlattenedUnionRef>>, CoreIrError> {
    match union.memory_space {
        MemorySpace::Smem => {
            let union_size = union
                .shape
                .first()
                .copied()
                .ok_or_else(|| value_error("SMEM RefUnion shape must contain its byte size"))?;
            let mut flattened = Vec::with_capacity(union.refs.len());
            let mut union_bytes = 0usize;
            for (group_idx, group) in union.refs.iter().enumerate() {
                let mut byte_offset = 0usize;
                let mut leaves = Vec::with_capacity(group.len());
                for reference in group {
                    let aligned = i64::try_from(byte_offset)
                        .map_err(|_| overflow_error("aligned reference offset exceeds i64"))?;
                    byte_offset = usize::try_from(align_to(aligned, SMEM_ALIGNMENT as i64)?)
                        .map_err(|_| overflow_error("aligned reference offset exceeds usize"))?;
                    leaves.push(FlattenedUnionRef {
                        spec: reference.clone(),
                        extract: ExtractAliasedRef::from_ref(
                            reference.dtype,
                            reference.shape.clone(),
                            byte_offset,
                            group_idx,
                        ),
                    });
                    byte_offset = byte_offset
                        .checked_add(leaf_bytes(reference.dtype, &reference.shape)?)
                        .ok_or_else(|| overflow_error("reference group size exceeds usize"))?;
                }
                union_bytes = union_bytes.max(byte_offset);
                flattened.push(leaves);
            }
            if union_bytes != union_size {
                return Err(assertion_error(format!(
                    "assert union_bytes == ref_union.shape[0], ({union_bytes}, {})",
                    union_size
                )));
            }
            Ok(flattened)
        }
        MemorySpace::Tmem => Err(CoreIrError::UnsupportedProvider {
            operation: "mosaic_gpu.flatten_ref_union TMEM (TMEM layout columns)",
        }),
        other => Err(not_implemented(format!(
            "Only SMEM and TMEM refs are supported. Got {}.",
            other.as_str()
        ))),
    }
}

/// Source `WGMMAAccumulatorRef`: a WGMMA accumulator reference description.
#[derive(Clone, Debug)]
pub struct WGMMAAccumulatorRef {
    /// The accumulator shape.
    pub shape: (usize, usize),
    /// The accumulator dtype.
    pub dtype: DType,
    /// The preinitialized value, when created via `init`.
    pub init: Option<crate::_src::core::CoreIrValue>,
}

impl WGMMAAccumulatorRef {
    /// The source's default accumulator dtype.
    pub const DEFAULT_DTYPE: DType = DType::Float32;

    /// Create an uninitialized accumulator reference.
    pub fn new(shape: (usize, usize), dtype: DType) -> Self {
        Self {
            shape,
            dtype,
            init: None,
        }
    }

    /// Source `init`: a preinitialized accumulator (run_state only).
    pub fn init(
        shape: (usize, usize),
        dtype: DType,
        value: crate::_src::core::CoreIrValue,
    ) -> Self {
        Self {
            shape,
            dtype,
            init: Some(value),
        }
    }

    /// Source `get_ref_aval`: preinitialized accumulators are rejected, and the
    /// accumulator ref aval needs the WGMMA abstract ref (a boundary).
    pub fn get_ref_aval(&self) -> CoreIrError {
        if self.init.is_some() {
            return value_error(
                "Preinitialized WGMMAAccumulatorRef only supported in pl.run_state.",
            );
        }
        CoreIrError::UnsupportedProvider {
            operation: "mosaic_gpu.WGMMAAccumulatorRef.get_ref_aval (WGMMA accumulator ref)",
        }
    }
}

/// Source `_extract_ref_and_transforms`: split a transformed ref into its
/// target and transforms; anything else yields the input with no transforms.
pub fn extract_ref_and_transforms(
    reference: Option<&TransformedRef>,
) -> (Option<TransformedRef>, Vec<Arc<dyn Transform>>) {
    match reference {
        Some(reference) => (Some(reference.clone()), reference.transforms().to_vec()),
        None => (None, Vec::new()),
    }
}
