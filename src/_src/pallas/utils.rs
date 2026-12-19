//! Port of `jax/_src/pallas/utils.py` (tiling arithmetic helpers).

/// Ceiling integer division `a / b`.
pub fn cdiv(a: usize, b: usize) -> usize {
    if b == 0 {
        0
    } else {
        a.div_ceil(b)
    }
}

/// Returns the smallest power of 2 greater than or equal to `n`.
pub fn next_power_of_2(n: usize) -> usize {
    if n <= 1 {
        1
    } else {
        n.next_power_of_two()
    }
}
