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

// ---------------------------------------------------------------------------
// Key helpers, sampling and stateful boundaries
// ---------------------------------------------------------------------------

use crate::_src::random::threefry2x32::apply_round;

/// Source `_fold_in`: mix `data` into the second key word, then apply one
/// Threefry round with rotation 13.
pub fn fold_in(key: [u32; 2], data: u32) -> [u32; 2] {
    let key1 = key[1].wrapping_add(data);
    apply_round([key[0], key1], 13)
}

/// Source `_random_bits`: 32-bit random bits sampled from the stateful PRNG.
pub fn random_bits(bit_width: usize) -> Result<(), CoreIrError> {
    validate_bit_width(bit_width)?;
    Err(CoreIrError::Source(SourceError::new(
        SourceErrorClass::NotImplementedError,
        "plm.random_bits needs the stateful prng_seed/random_bits primitives",
    )))
}

/// Source `to_pallas_key`: convert non-Pallas keys into Pallas keys.
pub fn to_pallas_key() -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::NotImplementedError,
        "to_pallas_key needs the typed PRNG key registry",
    ))
}

/// Validates the physical shape of a Pallas key before the PRNG provider call.
pub fn validate_pallas_key_shape(shape: &[usize]) -> Result<(), CoreIrError> {
    if shape != TPU_KEY_SHAPE {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!(
                "Pallas TPU keys must have shape {:?}, got {shape:?}",
                TPU_KEY_SHAPE
            ),
        )));
    }
    Ok(())
}

fn stateful_sampler_boundary(name: &'static str) -> CoreIrError {
    CoreIrError::UnsupportedProvider { operation: name }
}

pub fn stateful_bits() -> CoreIrError {
    stateful_sampler_boundary("pallas.mosaic.random.stateful_bits (PRNG provider)")
}

pub fn stateful_uniform() -> CoreIrError {
    stateful_sampler_boundary("pallas.mosaic.random.stateful_uniform (PRNG provider)")
}

pub fn stateful_normal() -> CoreIrError {
    stateful_sampler_boundary("pallas.mosaic.random.stateful_normal (PRNG provider)")
}

pub fn stateful_bernoulli() -> CoreIrError {
    stateful_sampler_boundary("pallas.mosaic.random.stateful_bernoulli (PRNG provider)")
}

/// Source `_pl_stateful_fold_in`: unsupported by design.
pub fn stateful_fold_in_error() -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::NotImplementedError,
        "stateful Pallas keys do not support fold_in",
    ))
}

/// Source `sample_block`: sample a block via `blocked_fold_in` plus the
/// blocked sampler, resolving the block index from `program_id` when absent.
#[allow(clippy::too_many_arguments)]
pub fn sample_block<F>(
    sampler: F,
    global_key: [u32; 2],
    block_size: &[usize],
    tile_size: &[usize],
    total_size: &[usize],
    block_index: Option<&[usize]>,
) -> Result<CoreIrValue, CoreIrError>
where
    F: Fn(crate::_src::random::prng::PrngKey, &[usize]) -> Result<CoreIrValue, CoreIrError>,
{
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
    let resolved: Vec<usize> = match block_index {
        Some(index) => index.to_vec(),
        None => {
            let mut indices = Vec::with_capacity(block_size.len());
            for axis in 0..block_size.len() {
                let value = crate::_src::pallas::primitives::program_id(axis)?;
                let index = (&*value as &dyn std::any::Any)
                    .downcast_ref::<num_bigint::BigInt>()
                    .and_then(|value| value.to_string().parse::<usize>().ok())
                    .ok_or_else(|| {
                        CoreIrError::Source(SourceError::new(
                            SourceErrorClass::NotImplementedError,
                            "sample_block needs a concrete program_id index",
                        ))
                    })?;
                indices.push(index);
            }
            indices
        }
    };
    let key = crate::_src::random::prng::PrngKey(global_key);
    let grid = crate::_src::blocked_sampler::blocked_fold_in(
        key, total_size, block_size, tile_size, &resolved,
    )?;
    crate::_src::blocked_sampler::sample_block(sampler, &grid, block_size, tile_size)
}

/// Re-export CoreIrValue for the sampler signature.
use crate::_src::core::CoreIrValue;
