//! Source translation of `jax/experimental/mosaic/gpu/tcgen05.py`
//! (constants and `create_instr_descriptor` bit encoder).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;
use crate::experimental::mosaic::gpu::fragmented_array::{LayoutDim, TiledLayoutSpec, Tiling};
use crate::experimental::mosaic::gpu::layouts::{FragmentedLayout, WarpOrLaneDim};

pub const MIN_SM_ARCH: &str = "sm_100a";
pub const TMEM_ROWS: usize = 128;
pub const TMEM_MAX_COLS: usize = 512;
pub const TMEM_EXCLUSIVE_MAX_COLS: usize = 576;
pub const TCGEN05_SMEM_DESCRIPTOR_BIT: u64 = 1 << 46;

fn overflow_error(msg: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::OverflowError, msg))
}

fn not_implemented(msg: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::NotImplementedError, msg))
}

fn value_error(msg: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, msg))
}

fn input_encoding(ty: DType, acc_dtype: DType) -> Result<u32, CoreIrError> {
    match ty {
        DType::Float16 if matches!(acc_dtype, DType::Float16 | DType::Float32) => Ok(0),
        DType::Bfloat16 if acc_dtype == DType::Float32 => Ok(1),
        DType::Float8E4M3Fn if matches!(acc_dtype, DType::Float16 | DType::Float32) => Ok(0),
        DType::Float8E5M2 if matches!(acc_dtype, DType::Float16 | DType::Float32) => Ok(1),
        DType::Int8 if acc_dtype == DType::Int32 => Ok(1),
        other => Err(not_implemented(format!(
            "Unsupported input dtype: {other:?}"
        ))),
    }
}

/// Exact bit-encoding translation of `create_instr_descriptor`.
#[allow(clippy::too_many_arguments)]
pub fn create_instr_descriptor(
    m: usize,
    n: usize,
    acc_dtype: DType,
    a_dtype: DType,
    b_dtype: DType,
    transpose_a: bool,
    transpose_b: bool,
    sparsity_selector: Option<u32>,
) -> Result<u32, CoreIrError> {
    let mut desc = 0_u32;
    if let Some(sel) = sparsity_selector {
        if sel >= 3 {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::AssertionError,
                "sparsity_selector must be less than 3",
            )));
        }
        desc |= sel;
        desc |= 1 << 2;
    }
    let d_type_val = match acc_dtype {
        DType::Float16 => 0_u32,
        DType::Float32 => 1_u32,
        DType::Int32 => 2_u32,
        other => {
            return Err(not_implemented(format!(
                "Unsupported accumulator dtype: {other:?}"
            )));
        }
    };
    desc |= d_type_val << 4;
    let a_val = input_encoding(a_dtype, acc_dtype)?;
    let b_val = input_encoding(b_dtype, acc_dtype)?;
    desc |= a_val << 7;
    desc |= b_val << 10;
    desc |= u32::from(transpose_a) << 15;
    desc |= u32::from(transpose_b) << 16;
    if n % 8 != 0 || n > 256 {
        return Err(value_error(format!(
            "N must be a multiple of 8 and <= 256, got: {n}"
        )));
    }
    desc |= ((n >> 3) as u32) << 17;
    if m % 16 != 0 || m > 256 {
        return Err(value_error(format!(
            "M must be a multiple of 16 and <= 256, got: {m}"
        )));
    }
    desc |= ((m >> 4) as u32) << 24;
    Ok(desc)
}

/// The native-independent TMEM layout descriptor used by front-end contracts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TMEMLayout {
    pub tiling: Tiling,
    pub warp_dims: Vec<LayoutDim>,
    pub lane_dims: Vec<LayoutDim>,
    pub vector_dim: isize,
}

impl TMEMLayout {
    pub fn new(
        tiling: Tiling,
        warp_dims: Vec<LayoutDim>,
        lane_dims: Vec<LayoutDim>,
        vector_dim: isize,
    ) -> Result<Self, CoreIrError> {
        let layout = Self {
            tiling,
            warp_dims,
            lane_dims,
            vector_dim,
        };
        layout.validate()?;
        Ok(layout)
    }

    fn validate(&self) -> Result<(), CoreIrError> {
        if self.tiling.tiles.is_empty() {
            return Err(value_error("TMEM layout requires at least one tile"));
        }
        let mut dimensions = Vec::new();
        for dimension in self.warp_dims.iter().chain(&self.lane_dims) {
            match dimension {
                LayoutDim::Dim(index) => {
                    if *index >= 0 {
                        return Err(value_error("TMEM layout dimensions must be negative"));
                    }
                    dimensions.push(*index);
                }
                LayoutDim::Replicated(_) => {}
                LayoutDim::Unreduced(_) => {
                    return Err(value_error(
                        "TMEM layouts do not support unreduced dimensions",
                    ));
                }
            }
        }
        if self.vector_dim >= 0 || dimensions.contains(&self.vector_dim) {
            return Err(value_error(
                "TMEM layout dimensions must be unique and negative",
            ));
        }
        Ok(())
    }

    pub fn base_tile_shape(&self) -> &[usize] {
        self.tiling.tiles.first().map(Vec::as_slice).unwrap_or(&[])
    }

    pub fn vector_length(&self) -> Result<usize, CoreIrError> {
        TiledLayoutSpec {
            tiling: self.tiling.clone(),
            warp_dims: self.warp_dims.clone(),
            lane_dims: self.lane_dims.clone(),
            vector_dim: self.vector_dim,
            unreduced_operation: None,
            check_canonical: false,
        }
        .vector_length()
    }

    pub fn replication_factor(&self) -> Result<usize, CoreIrError> {
        TiledLayoutSpec {
            tiling: self.tiling.clone(),
            warp_dims: self.warp_dims.clone(),
            lane_dims: self.lane_dims.clone(),
            vector_dim: self.vector_dim,
            unreduced_operation: None,
            check_canonical: false,
        }
        .replication_factor()
    }

    /// Validate a 2D shape and element bitwidth against this TMEM layout.
    pub fn check_type(&self, shape: &[usize], bitwidth: usize) -> Result<(), CoreIrError> {
        if shape.len() != 2 {
            return Err(value_error(format!(
                "TMEM can only represent 2D shapes, got {shape:?}"
            )));
        }
        if bitwidth == 0 || 32 % bitwidth != 0 {
            return Err(value_error(format!(
                "Unsupported TMEM bitwidth: {bitwidth}"
            )));
        }
        if self
            .base_tile_shape()
            .iter()
            .zip(shape)
            .any(|(&tile, &size)| size % tile != 0)
        {
            return Err(value_error(format!(
                "{shape:?} is not divisible into tiles of shape {:?}",
                self.base_tile_shape()
            )));
        }
        let fully_packed = 32 / bitwidth;
        let vector_length = self.vector_length()?;
        if vector_length != 1 && vector_length != fully_packed {
            return Err(value_error(format!(
                "For {bitwidth}-bit types, the vector length must be 1 or {fully_packed}, but got: {vector_length}"
            )));
        }
        Ok(())
    }

    pub fn cols_in_shape(&self, shape: &[usize], bitwidth: usize) -> Result<usize, CoreIrError> {
        self.check_type(shape, bitwidth)?;
        let elements = shape.iter().try_fold(1usize, |product, &size| {
            product
                .checked_mul(size)
                .ok_or_else(|| overflow_error("TMEM element count exceeds usize"))
        })?;
        let vector_length = self.vector_length()?;
        elements
            .checked_mul(self.replication_factor()?)
            .and_then(|value| value.checked_div(TMEM_ROWS))
            .and_then(|value| value.checked_div(vector_length))
            .ok_or_else(|| overflow_error("TMEM column count exceeds usize"))
    }

    pub fn as_tiled_layout(&self) -> Result<FragmentedLayout, CoreIrError> {
        let convert = |dim: &LayoutDim| -> Result<WarpOrLaneDim, CoreIrError> {
            match dim {
                LayoutDim::Dim(index) => Ok(WarpOrLaneDim::Dim(*index as i64)),
                LayoutDim::Replicated(times) => Ok(WarpOrLaneDim::Replicated(
                    crate::experimental::mosaic::gpu::layouts::Replicated { times: *times },
                )),
                LayoutDim::Unreduced(_) => Err(value_error(
                    "TMEM layouts do not support unreduced dimensions",
                )),
            }
        };
        Ok(FragmentedLayout::TiledLayout {
            tiles: self
                .tiling
                .tiles
                .iter()
                .map(|tile| tile.iter().map(|&size| size as i64).collect())
                .collect(),
            warp_dims: self
                .warp_dims
                .iter()
                .map(convert)
                .collect::<Result<Vec<_>, _>>()?,
            lane_dims: self
                .lane_dims
                .iter()
                .map(convert)
                .collect::<Result<Vec<_>, _>>()?,
            vector_dim: self.vector_dim as i64,
        })
    }
}

fn power_of_two(value: usize) -> bool {
    value != 0 && value.is_power_of_two()
}

/// TMEM layout for full-lane 128-row allocations.
pub fn tmem_default_layout(packing: usize) -> Result<TMEMLayout, CoreIrError> {
    if !power_of_two(packing) {
        return Err(value_error(format!(
            "Packing must be a power of 2, got: {packing}"
        )));
    }
    TMEMLayout::new(
        Tiling::new(vec![vec![TMEM_ROWS, packing], vec![32, packing]])?,
        vec![LayoutDim::Dim(-4)],
        vec![LayoutDim::Dim(-2)],
        -1,
    )
}

/// TMEM layout for 64-row non-collective allocations.
pub fn tmem_half_lane_layout(columns: usize, packing: usize) -> Result<TMEMLayout, CoreIrError> {
    if packing > columns / 2 || !power_of_two(packing) {
        return Err(value_error(format!(
            "Packing must be <= 8 and a power of 2, got: {packing}"
        )));
    }
    if !columns.is_multiple_of(16) {
        return Err(value_error(format!(
            "Columns must be a multiple of 16, got: {columns}"
        )));
    }
    TMEMLayout::new(
        Tiling::new(vec![
            vec![TMEM_ROWS / 2, columns],
            vec![32, columns / 2],
            vec![packing],
        ])?,
        vec![LayoutDim::Dim(-5)],
        vec![LayoutDim::Dim(-4), LayoutDim::Dim(-3)],
        -1,
    )
}

/// TMEM layout for 64-row collective allocations.
pub fn tmem_m64_collective_layout(
    columns: usize,
    packing: usize,
) -> Result<TMEMLayout, CoreIrError> {
    if packing > 8 || !power_of_two(packing) {
        return Err(value_error(format!(
            "Packing must be <= 8 and a power of 2, got: {packing}"
        )));
    }
    if !columns.is_multiple_of(16) {
        return Err(value_error(format!(
            "Columns must be a multiple of 16, got: {columns}"
        )));
    }
    TMEMLayout::new(
        Tiling::new(vec![
            vec![TMEM_ROWS / 2, columns],
            vec![32, columns / 2],
            vec![packing],
        ])?,
        vec![LayoutDim::Dim(-4), LayoutDim::Dim(-5)],
        vec![LayoutDim::Dim(-3)],
        -1,
    )
}

/// Register layout paired with [`tmem_m64_collective_layout`].
pub fn fa_m64_collective_layout(columns: usize) -> Result<FragmentedLayout, CoreIrError> {
    if !columns.is_multiple_of(16) {
        return Err(value_error(format!(
            "Columns must be a multiple of 16, got: {columns}"
        )));
    }
    Ok(FragmentedLayout::TiledLayout {
        tiles: vec![
            vec![(TMEM_ROWS / 2) as i64, columns as i64],
            vec![32, (columns / 2) as i64],
            vec![8, 8],
            vec![2],
        ],
        warp_dims: vec![WarpOrLaneDim::Dim(-6), WarpOrLaneDim::Dim(-7)],
        lane_dims: vec![WarpOrLaneDim::Dim(-3), WarpOrLaneDim::Dim(-2)],
        vector_dim: -1,
    })
}

/// Layout for scale factors in the `.scale_vec::1X` configuration.
pub fn scales_layout() -> Result<TMEMLayout, CoreIrError> {
    TMEMLayout::new(
        Tiling::new(vec![vec![128, 4], vec![32, 1]])?,
        vec![LayoutDim::Replicated(4)],
        vec![LayoutDim::Dim(-2)],
        -3,
    )
}

pub fn scales_128_lane_layout() -> Result<TMEMLayout, CoreIrError> {
    tmem_default_layout(4)
}
