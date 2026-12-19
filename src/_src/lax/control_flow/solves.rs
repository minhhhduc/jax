//! Port of `jax/_src/lax/control_flow/solves.py`.

/// Host fixed-point / custom linear solve wrapper using a user-provided solver closure.
pub fn custom_linear_solve<T, S>(solve: S, b: T) -> T
where
    S: FnOnce(T) -> T,
{
    solve(b)
}
