//! Source translation of `jax/_src/pallas/mosaic_gpu/layout_rules.py`
//! (`GPUTiledLayout` and tile validation).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

fn value_error(msg: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, msg))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GPUTiledLayout {
    pub tiling: Vec<Vec<usize>>,
    pub warp_dims: Vec<isize>,
    pub lane_dims: Vec<isize>,
    pub vector_dim: isize,
}

impl GPUTiledLayout {
    /// Returns the base tile shape (the first tiling level, or empty if none).
    pub fn base_tile_shape(&self) -> &[usize] {
        self.tiling.first().map(Vec::as_slice).unwrap_or(&[])
    }

    /// Validates an array shape against this layout's `base_tile_shape` matching
    /// `GPUTiledLayout.for_array`.
    pub fn validate_shape(&self, shape: &[usize]) -> Result<(), CoreIrError> {
        let base = self.base_tile_shape();
        let tile_ndim = base.len();
        if tile_ndim == 0 {
            return Err(value_error("0-dimensional tiles are not supported."));
        }
        if shape.len() < tile_ndim {
            return Err(value_error(format!(
                "Array of dimension {} can not be tiled with a {tile_ndim}-dimensional tile",
                shape.len()
            )));
        }
        let trailing = &shape[shape.len() - tile_ndim..];
        for (&s, &t) in trailing.iter().zip(base.iter()) {
            if t == 0 || !s.is_multiple_of(t) {
                return Err(value_error(format!(
                    "Array shape {shape:?} is not divisible by tile shape {base:?}"
                )));
            }
        }
        Ok(())
    }
}
