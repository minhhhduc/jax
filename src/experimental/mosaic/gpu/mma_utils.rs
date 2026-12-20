//! Source translation of `jax/experimental/mosaic/gpu/mma_utils.py`
//! (`Dim`, `encode_addr`, and `SmemDescriptor` slicing math).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
pub use crate::_src::pallas::utils::cdiv;

pub const MMA_ATOM_ROWS: usize = 8;

fn value_error(msg: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, msg))
}

fn overflow_error(msg: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::OverflowError, msg))
}

fn zero_division_error(msg: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ZeroDivisionError, msg))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dim {
    K,
    MN,
}

/// 16-byte encoded shared memory address `((byte_offset & 0x3FFFF) >> 4)`.
#[inline]
pub fn encode_addr(byte_offset: usize) -> Result<u64, CoreIrError> {
    let result = ((byte_offset as u64) & 0x3_FFFF) >> 4;
    if result << 4 != byte_offset as u64 {
        return Err(value_error(format!(
            "Cannot encode value in an MMA descriptor: {byte_offset}"
        )));
    }
    Ok(result)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SmemDescriptor {
    pub fastest_dim: Dim,
    pub desc_const: u64,
    pub mn_tiles: usize,
    pub k_tiles: usize,
    pub mn_tiling: usize,
    pub k_tiling: usize,
    pub mn_tile_stride: usize,
    pub k_tile_stride: usize,
    pub k_tiling_stride: usize,
    pub element_bitwidth: usize,
}

impl SmemDescriptor {
    /// Exact translation of `_slice_addr_offset`.
    pub fn slice_addr_offset(&self, mn_idx: usize, k_idx: usize) -> Result<u64, CoreIrError> {
        if self.mn_tiling == 0 || self.k_tiling == 0 {
            return Err(zero_division_error("integer division or modulo by zero"));
        }
        let mn_tile = mn_idx / self.mn_tiling;
        let mn_rem = mn_idx % self.mn_tiling;
        if mn_rem != 0 {
            return Err(value_error(format!(
                "MN offset {mn_idx} must be a multiple of tile size {}",
                self.mn_tiling
            )));
        }
        if self.fastest_dim == Dim::MN && !k_idx.is_multiple_of(MMA_ATOM_ROWS) {
            return Err(value_error(format!(
                "K offset {k_idx} must be a multiple of {MMA_ATOM_ROWS} when MN is fastest"
            )));
        }
        let k_tile = k_idx / self.k_tiling;
        let k_in_tile = k_idx % self.k_tiling;
        if mn_tile >= self.mn_tiles {
            let elements = self
                .mn_tiles
                .checked_mul(self.mn_tiling)
                .ok_or_else(|| overflow_error("MN descriptor shape exceeds host limits"))?;
            return Err(value_error(format!(
                "MN offset {mn_idx} out of bounds for {} elements",
                elements
            )));
        }
        if k_tile >= self.k_tiles {
            let elements = self
                .k_tiles
                .checked_mul(self.k_tiling)
                .ok_or_else(|| overflow_error("K descriptor shape exceeds host limits"))?;
            return Err(value_error(format!(
                "K offset {k_idx} out of bounds for {} elements",
                elements
            )));
        }
        let bit_offset = mn_tile
            .checked_mul(self.mn_tile_stride)
            .and_then(|value| value.checked_add(k_tile.checked_mul(self.k_tile_stride)?))
            .and_then(|value| value.checked_add(k_in_tile.checked_mul(self.k_tiling_stride)?))
            .and_then(|value| value.checked_mul(self.element_bitwidth))
            .ok_or_else(|| overflow_error("MMA descriptor bit offset exceeds host limits"))?;
        if !bit_offset.is_multiple_of(8) {
            return Err(value_error(format!(
                "Slice ({mn_idx}, {k_idx}) offset ({bit_offset} bits) must be byte-aligned"
            )));
        }
        encode_addr(bit_offset / 8)
    }

    /// Computes `(base_scale, offset)` descriptor pair for a non-crossing slice.
    pub fn encoded_offset(&self, mn_idx: usize, k_idx: usize) -> Result<(u64, u64), CoreIrError> {
        Ok((1, self.desc_const | self.slice_addr_offset(mn_idx, k_idx)?))
    }
}
