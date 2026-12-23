//! Source translation of `jax/experimental/mosaic/gpu/utils.py`
//! (constants, PTX constraint inference, and alignment helpers).

use std::collections::HashSet;
use std::ops::Range;

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::_src::dtypes::{DType, DTypeKind};
pub use crate::_src::pallas::helpers::{align_down, align_up, cdiv, is_power_of_2, next_power_of_2};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn not_implemented(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::NotImplementedError,
        message,
    ))
}

fn zero_division_error() -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::ZeroDivisionError,
        "integer division or modulo by zero",
    ))
}

pub const WARP_SIZE: usize = 32;
pub const WARPGROUP_SIZE: usize = 128;
pub const WARPS_IN_WARPGROUP: usize = WARPGROUP_SIZE / WARP_SIZE;
pub const DYNAMIC: i64 = -9_223_372_036_854_775_808;
pub const DYNAMIC32: i32 = -2_147_483_648;
pub const MBARRIER_BYTES: usize = 8;

/// Minimal IR type classification for [`ptx_constraint`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PtxValueType {
    Int(u16),
    Float(u16),
    Pointer { address_space: u32 },
}

/// Exact translation of `_ptx_constraint`.
pub fn ptx_constraint(ty: PtxValueType) -> Result<&'static str, CoreIrError> {
    match ty {
        PtxValueType::Int(1) => Ok("b"),
        PtxValueType::Int(16) => Ok("h"),
        PtxValueType::Int(32) => Ok("r"),
        PtxValueType::Int(64) => Ok("l"),
        PtxValueType::Float(16) => Ok("h"),
        PtxValueType::Float(32) => Ok("f"),
        PtxValueType::Float(64) => Ok("d"),
        PtxValueType::Pointer { address_space } => {
            if address_space == 0 || address_space == 1 {
                Ok("l")
            } else {
                Ok("r")
            }
        }
        other => Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::NotImplementedError,
            format!("Unknown PTX constraint for type: {other:?}"),
        ))),
    }
}

/// Frontend checks performed by `debug_print` before emitting GPU IR.
pub fn validate_debug_print(
    uniform: bool,
    scope_present: bool,
    vector_rank: usize,
) -> Result<(), CoreIrError> {
    if !uniform && scope_present {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "Cannot specify scope to a non-uniform debug_print.",
        )));
    }
    if vector_rank > 1 {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::NotImplementedError,
            "2D+ vectors are not supported in debug_print",
        )));
    }
    Ok(())
}

/// The `jaxlib.mosaic.dialect.gpu.AddressSpace` variants this port models.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuAddressSpace {
    /// Source `gpu.AddressSpace.Global`.
    Global,
    /// Source `gpu.AddressSpace.Workgroup`.
    Workgroup,
}

impl GpuAddressSpace {
    /// Source `gpu_address_space_to_nvptx` (the two supported variants).
    pub const fn to_nvptx(self) -> usize {
        match self {
            Self::Global => 1,
            Self::Workgroup => 3,
        }
    }
}

/// Source `WORKGROUP_NVPTX_ADDRESS_SPACE`.
pub const WORKGROUP_NVPTX_ADDRESS_SPACE: usize = GpuAddressSpace::Workgroup.to_nvptx();

/// Source `get_contiguous_strides`: row-major strides for `xs`.
pub fn get_contiguous_strides(xs: &[usize]) -> Result<Vec<usize>, CoreIrError> {
    let mut strides = Vec::with_capacity(xs.len());
    let mut stride = 1usize;
    for &dim in xs.iter().rev() {
        strides.push(stride);
        stride = stride.checked_mul(dim).ok_or_else(|| {
            CoreIrError::Source(SourceError::new(
                SourceErrorClass::OverflowError,
                "contiguous stride exceeds host limits",
            ))
        })?;
    }
    strides.reverse();
    Ok(strides)
}

/// Source `dump_to_file_or_stdout`: writes `content` to `path/name` when `path`
/// is non-empty, otherwise prints it. Write failures fall back to stdout.
pub fn dump_to_file_or_stdout(
    content: &str,
    name: &str,
    path: &str,
) -> Result<(), CoreIrError> {
    if name.is_empty() {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "name must be non-empty",
        )));
    }
    if path.is_empty() {
        println!("{content}");
        return Ok(());
    }
    let filepath = std::path::Path::new(path).join(name);
    match std::fs::write(&filepath, format!("{content}\n")) {
        Ok(()) => Ok(()),
        Err(error) => {
            eprintln!("Failed to write output to {}: {error}", filepath.display());
            eprintln!("Output will be written to stdout instead.");
            println!("{content}");
            Ok(())
        }
    }
}

/// Source `ThreadSubset` (`IntEnum`: `WARP = 1`, `WARPGROUP = 2`, `BLOCK = 3`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum ThreadSubset {
    Warp = 1,
    Warpgroup = 2,
    Block = 3,
}

/// Source `DynamicSlice`: a slice `[base, base + length)` with static or dynamic base.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DynamicSlice {
    /// Static starting offset (`None` represents a dynamic IR value).
    pub base: Option<usize>,
    /// Non-negative slice length.
    pub length: usize,
}

impl DynamicSlice {
    /// Source `__post_init__` with a static integer base.
    pub fn new(base: i64, length: i64) -> Result<Self, CoreIrError> {
        if base < 0 {
            return Err(value_error(format!("base must be non-negative, got {base}")));
        }
        if length < 0 {
            return Err(value_error(format!(
                "length must be non-negative, got {length}"
            )));
        }
        Ok(Self {
            base: Some(base as usize),
            length: length as usize,
        })
    }

    /// Source `__post_init__` with a dynamic IR value base (only `length` is checked statically).
    pub fn dynamic(length: i64) -> Result<Self, CoreIrError> {
        if length < 0 {
            return Err(value_error(format!(
                "length must be non-negative, got {length}"
            )));
        }
        Ok(Self {
            base: None,
            length: length as usize,
        })
    }
}

/// Source `ds = DynamicSlice` alias constructor.
pub fn ds(base: i64, length: i64) -> Result<DynamicSlice, CoreIrError> {
    DynamicSlice::new(base, length)
}

/// Source `Partition`: maps source chunk coordinates to target block slices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Partition {
    pub source_bounds: Vec<usize>,
    pub target_bounds: Vec<usize>,
    pub partition: Vec<Option<usize>>,
}

impl Partition {
    /// Source `Partition.__init__` pure validation.
    pub fn new(
        elements: Vec<usize>,
        partition: Vec<Option<usize>>,
        num_chunks: Option<Vec<usize>>,
        chunk_size: Option<Vec<usize>>,
    ) -> Result<Self, CoreIrError> {
        if elements.len() != partition.len() {
            return Err(value_error(
                "elements and partition must have the same length",
            ));
        }
        if num_chunks.is_none() == chunk_size.is_none() {
            return Err(value_error(
                "Exactly one of num_chunks and chunk_size must be specified",
            ));
        }
        let source_bounds = if let Some(chunks) = num_chunks {
            chunks
        } else {
            let chunk_size = chunk_size.expect("checked above");
            if chunk_size.len() != elements.len() {
                return Err(value_error(
                    "chunk_size and elements must have the same length",
                ));
            }
            let mut bounds = Vec::with_capacity(elements.len());
            for (&els, &chunk) in elements.iter().zip(&chunk_size) {
                if chunk == 0 {
                    return Err(zero_division_error());
                }
                if !els.is_multiple_of(chunk) {
                    return Err(value_error(format!(
                        "Non-divisible partition: ({elements:?}, {chunk_size:?})"
                    )));
                }
                bounds.push(els / chunk);
            }
            bounds
        };

        let mut seen_dims = HashSet::new();
        for &p in &partition {
            let Some(p) = p else { continue };
            if p >= source_bounds.len() || !seen_dims.insert(p) {
                return Err(value_error(format!(
                    "Invalid partition dimension: {p} for source_bounds {source_bounds:?}"
                )));
            }
        }
        for (&tb, &p) in elements.iter().zip(&partition) {
            if let Some(p) = p {
                let bound = source_bounds[p];
                if bound == 0 {
                    return Err(zero_division_error());
                }
                if !tb.is_multiple_of(bound) {
                    return Err(value_error("Non-divisible partitioning"));
                }
            }
        }
        Ok(Self {
            source_bounds,
            target_bounds: elements,
            partition,
        })
    }

    /// Source `Partition.num_chunks`.
    pub fn num_chunks(&self) -> &[usize] {
        &self.source_bounds
    }

    /// Source `Partition.target_block_shape`.
    pub fn target_block_shape(&self) -> Vec<usize> {
        self.target_bounds
            .iter()
            .zip(&self.partition)
            .map(|(&tb, &p)| match p {
                None => tb,
                Some(dim) => tb / self.source_bounds[dim],
            })
            .collect()
    }

    /// Source `Partition.get_base`: emits MLIR index arithmetic.
    pub fn get_base_boundary() -> CoreIrError {
        CoreIrError::UnsupportedProvider {
            operation: "mosaic_gpu.Partition.get_base (MLIR index arithmetic)",
        }
    }
}

/// Source `Partition1D`: 1D wrapper around [`Partition`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Partition1D {
    pub partition: Partition,
}

impl Partition1D {
    /// Source `Partition1D.__init__` pure validation.
    pub fn new(
        elements: usize,
        num_chunks: Option<usize>,
        chunk_size: Option<usize>,
    ) -> Result<Self, CoreIrError> {
        if num_chunks.is_none() == chunk_size.is_none() {
            return Err(value_error(
                "Exactly one of num_chunks and chunk_size must be specified",
            ));
        }
        let partition = Partition::new(
            vec![elements],
            vec![Some(0)],
            num_chunks.map(|n| vec![n]),
            chunk_size.map(|c| vec![c]),
        )?;
        Ok(Self { partition })
    }

    /// Source `Partition1D.num_chunks`.
    pub fn num_chunks(&self) -> usize {
        self.partition.source_bounds[0]
    }

    /// The block size along the partitioned 1D axis.
    pub fn target_block_shape(&self) -> usize {
        self.partition.target_block_shape()[0]
    }

    /// Source `Partition1D.refine` (without IR base offset).
    pub fn refine(
        &self,
        num_chunks: Option<usize>,
        chunk_size: Option<usize>,
    ) -> Result<Self, CoreIrError> {
        Self::new(self.target_block_shape(), num_chunks, chunk_size)
    }
}

/// Source `tile_shape`.
pub fn tile_shape(shape: &[usize], tiling: &[usize]) -> Result<Vec<usize>, CoreIrError> {
    if tiling.len() > shape.len() {
        return Err(value_error(format!(
            "Expected tiling to be at most rank of shape. Got tiling: {tiling:?} (rank: {}) and shape {shape:?} (rank: {}).",
            tiling.len(),
            shape.len()
        )));
    }
    if tiling.is_empty() {
        return Ok(shape.to_vec());
    }
    let split = shape.len() - tiling.len();
    let mut out = Vec::with_capacity(shape.len() + tiling.len());
    out.extend_from_slice(&shape[..split]);
    for (&s, &t) in shape[split..].iter().zip(tiling) {
        if t == 0 {
            return Err(zero_division_error());
        }
        if !s.is_multiple_of(t) {
            return Err(value_error(format!(
                "Non-divisible tiling: ({shape:?}, {tiling:?})"
            )));
        }
        out.push(s / t);
    }
    out.extend_from_slice(tiling);
    Ok(out)
}

/// Source `reduce_shape`.
pub fn reduce_shape(shape: &[usize], axes: &[usize], keep_dims: bool) -> Vec<usize> {
    let mut res = Vec::with_capacity(shape.len());
    for (i, &dim) in shape.iter().enumerate() {
        if axes.contains(&i) {
            if keep_dims {
                res.push(1);
            }
        } else {
            res.push(dim);
        }
    }
    res
}

/// Source `ceil_div`: delegates to [`cdiv`].
pub fn ceil_div(x: usize, y: usize) -> Result<usize, CoreIrError> {
    cdiv(x, y)
}

/// Source `is_signed`: `Some(false)` for bool/unsigned int, `Some(true)` for
/// signed int, `None` for non-integral types.
pub fn is_signed(dtype: DType) -> Option<bool> {
    match dtype.kind() {
        DTypeKind::Bool | DTypeKind::UnsignedInteger => Some(false),
        DTypeKind::SignedInteger => Some(true),
        _ => None,
    }
}

/// Source `Arch`: ordered GPU SM architecture descriptor `(major, minor)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Arch {
    pub major: u32,
    pub minor: u32,
}

impl Arch {
    pub const fn new(major: u32, minor: u32) -> Self {
        Self { major, minor }
    }

    /// Pure parsing contract from `_infer_arch` for `compute_capability` strings.
    pub fn parse_compute_capability(arch_name: &str) -> Result<Self, CoreIrError> {
        if arch_name.starts_with("gfx") {
            return Err(value_error(format!(
                "Mosaic GPU does not yet support AMD ROCm devices. Got compute_capability: {arch_name}"
            )));
        }
        let Some((major, minor)) = arch_name.split_once('.') else {
            return Err(value_error(format!(
                "Invalid compute_capability string: {arch_name}"
            )));
        };
        let major = major
            .parse::<u32>()
            .map_err(|_| value_error(format!("Invalid compute_capability string: {arch_name}")))?;
        let minor = minor
            .parse::<u32>()
            .map_err(|_| value_error(format!("Invalid compute_capability string: {arch_name}")))?;
        Ok(Self { major, minor })
    }
}

pub const HOPPER: Arch = Arch::new(9, 0);
pub const BLACKWELL: Arch = Arch::new(10, 0);
pub const RUBIN: Arch = Arch::new(10, 7);

/// Source `MultimemReductionOp = Literal["add", "min", "max", "and", "or", "xor"]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MultimemReductionOp {
    Add,
    Min,
    Max,
    And,
    Or,
    Xor,
}

impl MultimemReductionOp {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::Min => "min",
            Self::Max => "max",
            Self::And => "and",
            Self::Or => "or",
            Self::Xor => "xor",
        }
    }

    pub fn parse(name: &str) -> Result<Self, CoreIrError> {
        match name {
            "add" => Ok(Self::Add),
            "min" => Ok(Self::Min),
            "max" => Ok(Self::Max),
            "and" => Ok(Self::And),
            "or" => Ok(Self::Or),
            "xor" => Ok(Self::Xor),
            other => Err(value_error(format!(
                "Unsupported MultimemReductionOp: {other}"
            ))),
        }
    }
}

/// Scalar type classification for [`debug_scalar_ty_format`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DebugScalarType {
    Index,
    Integer(u16),
    F32,
    F16,
    Bf16,
    Float8E8M0Fnu,
    Float8E5M3Fnu,
    Other(String),
}

/// Source `_debug_scalar_ty_format` format specifier contract.
pub fn debug_scalar_ty_format(ty: &DebugScalarType) -> Result<&'static str, CoreIrError> {
    match ty {
        DebugScalarType::Index | DebugScalarType::Integer(_) => Ok("%llu"),
        DebugScalarType::F32
        | DebugScalarType::Bf16
        | DebugScalarType::F16
        | DebugScalarType::Float8E5M3Fnu => Ok("%f"),
        DebugScalarType::Float8E8M0Fnu => Ok("%u"),
        DebugScalarType::Other(name) => Err(not_implemented(format!("Can't print the type {name}"))),
    }
}

/// Convenience wrapper over [`debug_scalar_ty_format`] for [`DType`].
pub fn debug_scalar_dtype_format(dtype: DType) -> Result<&'static str, CoreIrError> {
    let ty = match dtype {
        DType::Float32 => DebugScalarType::F32,
        DType::Float16 => DebugScalarType::F16,
        DType::Bfloat16 => DebugScalarType::Bf16,
        DType::Float8E8M0Fnu => DebugScalarType::Float8E8M0Fnu,
        DType::Float8E5M3Fnu => DebugScalarType::Float8E5M3Fnu,
        d if matches!(
            d.kind(),
            DTypeKind::Bool | DTypeKind::SignedInteger | DTypeKind::UnsignedInteger
        ) =>
        {
            DebugScalarType::Integer(0)
        }
        other => DebugScalarType::Other(other.to_string()),
    };
    debug_scalar_ty_format(&ty)
}

/// Source `_is_contiguous_shape_slice`: `strides = None` represents a non-strided
/// (default contiguous) memref layout.
pub fn is_contiguous_shape_slice(
    shape: &[usize],
    strides: Option<&[usize]>,
    dim_slice: Range<usize>,
) -> bool {
    let Some(strides) = strides else {
        return true;
    };
    let end = dim_slice.end.min(shape.len()).min(strides.len());
    let start = dim_slice.start.min(end);
    let shape = &shape[start..end];
    let strides = &strides[start..end];
    for i in 1..shape.len() {
        if strides[i].checked_mul(shape[i]) != Some(strides[i - 1]) {
            return false;
        }
    }
    true
}

/// Source `is_memref_transposed`: true iff strides are not non-increasing.
pub fn is_memref_transposed(strides: &[usize]) -> bool {
    let mut prev_stride: Option<usize> = None;
    for &stride in strides {
        if prev_stride.is_some_and(|prev| stride > prev) {
            return true;
        }
        prev_stride = Some(stride);
    }
    false
}
