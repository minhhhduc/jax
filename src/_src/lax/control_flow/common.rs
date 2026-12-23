//! Port of `jax/_src/lax/control_flow/common.py`.

pub fn check_callable_arity(expected: usize, actual: usize) -> Result<(), &'static str> {
    if expected != actual {
        Err("control_flow branch arity mismatch")
    } else {
        Ok(())
    }
}
