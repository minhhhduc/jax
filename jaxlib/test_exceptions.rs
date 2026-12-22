//! Python-free counterpart of the native `jaxlib.test_exceptions` fixture.

use crate::_jax::runtime_error::JaxRuntimeError;

pub fn returns_status() -> Result<(), JaxRuntimeError> {
    Err(JaxRuntimeError::new("we are testing a status", 3))
}

pub fn throws_string() -> Result<(), JaxRuntimeError> {
    Err(JaxRuntimeError::new("we are testing a string", 2))
}
