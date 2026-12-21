//! Source translation of `jax/experimental/mosaic/gpu/dialect_lowering.py`
//! (`LoweringContext::check_collective`).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::experimental::mosaic::gpu::launch_context::{MemRefTransform, TileTransform};
use crate::experimental::mosaic::gpu::layouts::{SwizzlingMode, TransformAttr};

pub const KERNEL_NAME: &str = "dialect_lowering";

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LoweringContextState {
    pub auto_barriers: bool,
    pub smem_requested_bytes: usize,
    pub is_collective_kernel: Option<bool>,
}

impl LoweringContextState {
    /// Checks that the collective attribute is consistent across operations.
    pub fn check_collective(&mut self, collective: Option<bool>) -> Result<(), CoreIrError> {
        let Some(c) = collective else {
            return Ok(());
        };
        match self.is_collective_kernel {
            None => {
                self.is_collective_kernel = Some(c);
                Ok(())
            }
            Some(prev) if prev == c => Ok(()),
            Some(_) => Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                "Collective attributes are inconsistent across operations in the kernel.",
            ))),
        }
    }
}

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn zero_division_error() -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::ZeroDivisionError,
        "integer division or modulo by zero",
    ))
}

fn overflow_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::OverflowError, message))
}

/// Read the unique swizzle transform from a Mosaic transform-attribute list.
pub fn swizzle_from_transforms_attr(
    attrs: &[TransformAttr],
) -> Result<SwizzlingMode, CoreIrError> {
    let mut swizzle = None;
    for attr in attrs {
        let TransformAttr::Swizzle { mode } = attr else {
            continue;
        };
        if swizzle.replace(*mode).is_some() {
            return Err(value_error("Found multiple SwizzleTransformAttr"));
        }
    }
    Ok(swizzle.unwrap_or(SwizzlingMode::NoSwizzle))
}

/// Decode tile transforms while ignoring the separate swizzle descriptor.
pub fn memref_transforms_from_transforms_attr(
    attrs: &[TransformAttr],
) -> Vec<MemRefTransform> {
    attrs
        .iter()
        .filter_map(|attr| match attr {
            TransformAttr::Tile { tiling } => Some(MemRefTransform::Tile(TileTransform {
                tiling: tiling.clone(),
                rounding: None,
            })),
            TransformAttr::Swizzle { .. } => None,
        })
        .collect()
}

/// Tile trailing offsets, requiring each offset to start on a tile boundary.
pub fn tile_offset(offsets: &[usize], tiling: &[usize]) -> Result<Vec<usize>, CoreIrError> {
    if tiling.is_empty() {
        return Ok(offsets.to_vec());
    }
    if offsets.len() < tiling.len() {
        return Err(value_error(format!(
            "Offsets {offsets:?} have lower rank than tiling {tiling:?}"
        )));
    }
    let split = offsets.len() - tiling.len();
    let mut result = offsets[..split].to_vec();
    for (&offset, &tile) in offsets[split..].iter().zip(tiling) {
        if tile == 0 {
            return Err(zero_division_error());
        }
        if offset % tile != 0 {
            return Err(value_error(format!(
                "Offset {offset} is not divisible by tile size {tile}"
            )));
        }
        result.push(offset / tile);
    }
    result.extend(std::iter::repeat_n(0, tiling.len()));
    Ok(result)
}

/// Tile trailing strides while preserving the physical order of dimensions.
pub fn tile_strides(strides: &[usize], tiling: &[usize]) -> Result<Vec<usize>, CoreIrError> {
    if tiling.is_empty() {
        return Ok(strides.to_vec());
    }
    if strides.len() < tiling.len() {
        return Err(value_error(format!(
            "Strides {strides:?} have lower rank than tiling {tiling:?}"
        )));
    }
    if tiling.contains(&0) {
        return Err(zero_division_error());
    }
    let split = strides.len() - tiling.len();
    let trailing = &strides[split..];
    let mut ordered_all = strides.to_vec();
    ordered_all.sort_unstable_by(|left, right| right.cmp(left));
    let mut ordered_set = ordered_all[ordered_all.len() - tiling.len()..].to_vec();
    ordered_set.sort_unstable();
    let mut trailing_set = trailing.to_vec();
    trailing_set.sort_unstable();
    if ordered_set != trailing_set {
        return Err(value_error(format!(
            "Can not tile strides when tiled dimensions have been transposed with untiled dimensions. Strides: {strides:?}, tiling: {tiling:?}"
        )));
    }

    let mut order: Vec<usize> = (0..tiling.len()).collect();
    order.sort_by(|&left, &right| {
        (trailing[right], tiling[right]).cmp(&(trailing[left], tiling[left]))
    });
    let ordered_tiling: Vec<usize> = order.iter().map(|&index| tiling[index]).collect();
    let ordered_strides: Vec<usize> = order.iter().map(|&index| trailing[index]).collect();
    let mut tiled_tiling_strides = vec![1usize];
    for &tile in ordered_tiling.iter().rev() {
        tiled_tiling_strides.push(
            tiled_tiling_strides
                .last()
                .copied()
                .unwrap()
                .checked_mul(tile)
                .ok_or_else(|| overflow_error("tiled stride exceeds usize"))?,
        );
    }

    let mut previous_stride = *ordered_strides.last().unwrap();
    for (&stride, &tile) in ordered_strides[..ordered_strides.len() - 1]
        .iter()
        .rev()
        .zip(ordered_tiling[1..].iter().rev())
    {
        let divisor = previous_stride
            .checked_mul(tile)
            .ok_or_else(|| overflow_error("tiled stride exceeds usize"))?;
        if divisor == 0 {
            return Err(zero_division_error());
        }
        if stride % divisor != 0 {
            return Err(value_error(format!(
                "Stride {stride} is not divisible by {divisor} (tile size = {tile}). Strides: {strides:?}, tiling: {tiling:?}"
            )));
        }
        tiled_tiling_strides.push(
            (stride / divisor)
                .checked_mul(*tiled_tiling_strides.last().unwrap())
                .ok_or_else(|| overflow_error("tiled stride exceeds usize"))?,
        );
        previous_stride = stride;
    }
    tiled_tiling_strides.reverse();

    let mut result = strides[..split].to_vec();
    for index in 0..tiling.len() {
        let ordered_index = order.iter().position(|&original| original == index).unwrap();
        result.push(tiled_tiling_strides[ordered_index]);
    }
    for index in 0..tiling.len() {
        let ordered_index = order.iter().position(|&original| original == index).unwrap();
        result.push(tiled_tiling_strides[tiling.len() + ordered_index]);
    }
    Ok(result)
}
