//! Source translation of `jax/experimental/mosaic/gpu/utils.py`
//! (constants, PTX constraint inference, and alignment helpers).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
pub use crate::_src::pallas::helpers::{align_down, align_up, cdiv, is_power_of_2, next_power_of_2};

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
