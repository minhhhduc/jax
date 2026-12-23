//! Contract for the Flax VAE fixture.

use crate::_src::core::CoreIrError;

use super::{unsupported, value_error};

pub const MODULE_NAME: &str = "vae";
pub const SYMBOLS: &[&str] = &["Encoder", "Decoder", "VAE", "reparameterize"];
pub const DEFAULT_LATENTS: usize = 20;
pub const DECODER_OUTPUT_WIDTH: usize = 784;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Encoder {
    pub latents: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Decoder;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Vae {
    pub latents: usize,
}

impl Default for Vae {
    fn default() -> Self { Self { latents: DEFAULT_LATENTS } }
}

pub fn validate_latents(latents: usize) -> Result<(), CoreIrError> {
    if latents == 0 { return Err(value_error("latents must be positive")); }
    Ok(())
}

pub fn reparameterize_contract(latents: usize) -> Result<(usize, usize), CoreIrError> {
    validate_latents(latents)?;
    Ok((latents, latents))
}

pub fn run(_model: Vae) -> Result<(), CoreIrError> {
    Err(unsupported("jax2tf.tests.flax_models.vae Flax runtime"))
}
