//! Contract for the Flax PPO actor-critic fixture.

use crate::_src::core::CoreIrError;

use super::{unsupported, value_error};

pub const MODULE_NAME: &str = "actor_critic";
pub const SYMBOLS: &[&str] = &["ActorCritic"];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ActorCritic {
    pub num_outputs: usize,
}

impl ActorCritic {
    pub fn new(num_outputs: usize) -> Result<Self, CoreIrError> {
        if num_outputs == 0 {
            return Err(value_error("num_outputs must be positive"));
        }
        Ok(Self { num_outputs })
    }

    pub const fn output_widths(self) -> (usize, usize) {
        (self.num_outputs, 1)
    }
}

pub fn call(_model: ActorCritic) -> Result<(), CoreIrError> {
    Err(unsupported("jax2tf.tests.flax_models.actor_critic Flax runtime"))
}
