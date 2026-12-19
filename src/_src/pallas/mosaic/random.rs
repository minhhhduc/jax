//! Source translation of `jax/_src/pallas/mosaic/random.py`.

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
pub use crate::_src::random::prng::PrngKey;
pub use crate::_src::random::threefry4x32::threefry_4x32;

pub const TPU_KEY_SHAPE: [usize; 2] = [1, 2];
pub const TPU_KEY_NAME: &str = "pallas_tpu";
pub const TPU_KEY_TAG: &str = "pl";
pub const TPU_STATEFUL_NAME: &str = "_pallas_internal_stateful";
pub const TPU_STATEFUL_TAG: &str = "_pl_stateful";

/// Returns `true` if `impl_name` is a Pallas-specific PRNG implementation.
pub fn is_pallas_impl(impl_name: &str) -> bool {
    impl_name == TPU_KEY_NAME || impl_name == TPU_STATEFUL_NAME
}

/// Validates bit width for Pallas TPU random bits (must be 32).
pub fn validate_bit_width(bit_width: usize) -> Result<(), CoreIrError> {
    if bit_width != 32 {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "Bit width must be 32",
        )));
    }
    Ok(())
}

/// Broadcasts a scalar seed into a `(1, 2)` `u32` Pallas key.
pub fn seed_func(seed: i32) -> [u32; 2] {
    [seed as u32, seed as u32]
}

/// Source `_split`: Pallas keys cannot be split directly.
pub fn split_key_error() -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::NotImplementedError,
        "Cannot split a Pallas key. Use fold_in instead to generate new keys.",
    ))
}

/// Validates `block_size` and `tile_size` rank equality for `sample_block`.
pub fn validate_sample_block_shapes(
    block_size: &[usize],
    tile_size: &[usize],
) -> Result<(), CoreIrError> {
    if block_size.len() != tile_size.len() {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!(
                "block_size ({}) and tile_size ({}) must have the same length.",
                block_size.len(),
                tile_size.len()
            ),
        )));
    }
    Ok(())
}
