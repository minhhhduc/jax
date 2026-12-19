//! Port of `jax/_src/random/threefry4x32.py` (Threefry-4x32 stub wrapping 2x32 pairs).

use super::threefry2x32::threefry_2x32;

pub fn threefry_4x32(key: [u32; 4], count: [u32; 4]) -> [u32; 4] {
    let lo = threefry_2x32([key[0], key[1]], [count[0], count[1]]);
    let hi = threefry_2x32([key[2], key[3]], [count[2], count[3]]);
    [lo[0], lo[1], hi[0], hi[1]]
}
