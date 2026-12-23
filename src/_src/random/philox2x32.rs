//! Port of `jax/_src/random/philox2x32.py` (standard 10-round Philox-2x32 PRNG).

const PHILOX_M2X32_0: u32 = 0xD256D193;
const PHILOX_W32_0: u32 = 0x9E3779B9;

#[inline]
fn mulhilo32(a: u32, b: u32) -> (u32, u32) {
    let prod = (a as u64) * (b as u64);
    ((prod >> 32) as u32, prod as u32)
}

/// Runs `rounds` (standard: 10) of Philox-2x32 on `key` and `count`.
pub fn philox_2x32_rounds(mut key: u32, mut count: [u32; 2], rounds: usize) -> [u32; 2] {
    for _ in 0..rounds {
        let (hi, lo) = mulhilo32(PHILOX_M2X32_0, count[0]);
        count = [hi ^ key ^ count[1], lo];
        key = key.wrapping_add(PHILOX_W32_0);
    }
    count
}

/// Standard 10-round Philox-2x32.
pub fn philox_2x32(key: u32, count: [u32; 2]) -> [u32; 2] {
    philox_2x32_rounds(key, count, 10)
}

/// Compatibility wrapper taking a 2-word key (folds words with XOR).
pub fn philox_2x32_compat(key: [u32; 2], count: [u32; 2]) -> [u32; 2] {
    philox_2x32(key[0] ^ key[1], count)
}
