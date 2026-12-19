//! Port of `jax/_src/lax/control_flow/conditionals.py`.

/// Host `lax.cond(pred, true_fun, false_fun, operand)`.
pub fn cond<T, F1, F2>(pred: bool, true_fun: F1, false_fun: F2, operand: T) -> T
where
    F1: FnOnce(T) -> T,
    F2: FnOnce(T) -> T,
{
    if pred { true_fun(operand) } else { false_fun(operand) }
}

/// Host `lax.switch(index, branches, operand)` with upstream clamping.
pub fn switch<T, F>(index: isize, branches: &[F], operand: T) -> Result<T, &'static str>
where
    F: Fn(T) -> T,
{
    if branches.is_empty() {
        return Err("switch requires at least one branch");
    }
    let idx = index.clamp(0, (branches.len() - 1) as isize) as usize;
    Ok(branches[idx](operand))
}
