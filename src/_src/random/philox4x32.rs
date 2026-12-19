//! Port of `jax/_src/random/philox4x32.py` (standard 10-round Philox-4x32 PRNG).

const PHILOX_M4X32_0: u32 = 0xD2511F53;
const PHILOX_M4X32_1: u32 = 0xCD9E8D57;
const PHILOX_W32_0: u32 = 0x9E3779B9;
const PHILOX_W32_1: u32 = 0xBB67AE85;

#[inline]
fn mulhilo32(a: u32, b: u32) -> (u32, u32) {
    let prod = (a as u64) * (b as u64);
    ((prod >> 32) as u32, prod as u32)
}

/// Runs `rounds` (standard: 10) of Philox-4x32 on `key` and `count`.
pub fn philox_4x32_rounds(mut key: [u32; 2], mut count: [u32; 4], rounds: usize) -> [u32; 4] {
    for _ in 0..rounds {
        let (hi0, lo0) = mulhilo32(PHILOX_M4X32_0, count[0]);
        let (hi1, lo1) = mulhilo32(PHILOX_M4X32_1, count[2]);
        count = [hi1 ^ count[1] ^ key[0], lo1, hi0 ^ count[3] ^ key[1], lo0];
        key[0] = key[0].wrapping_add(PHILOX_W32_0);
        key[1] = key[1].wrapping_add(PHILOX_W32_1);
    }
    count
}

/// Standard 10-round Philox-4x32.
pub fn philox_4x32(key: [u32; 2], count: [u32; 4]) -> [u32; 4] {
    philox_4x32_rounds(key, count, 10)
}

/// Compatibility wrapper taking a 4-word key (folds pairs with XOR).
pub fn philox_4x32_compat(key: [u32; 4], count: [u32; 4]) -> [u32; 4] {
    philox_4x32([key[0] ^ key[2], key[1] ^ key[3]], count)
}
