//! Port of `jax/_src/pallas/helpers.py` (tile alignment and shape helpers).

pub use crate::_src::pallas::utils::{cdiv, next_power_of_2};

pub fn is_power_of_2(x: usize) -> bool {
    x != 0 && (x & (x - 1)) == 0
}

pub fn align_up(x: usize, alignment: usize) -> usize {
    assert!(alignment > 0, "alignment must be positive");
    cdiv(x, alignment) * alignment
}

pub fn align_down(x: usize, alignment: usize) -> usize {
    assert!(alignment > 0, "alignment must be positive");
    (x / alignment) * alignment
}

pub fn prod_usize(shape: &[usize]) -> usize {
    shape.iter().copied().product()
}
