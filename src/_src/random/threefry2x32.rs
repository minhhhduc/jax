//! Port of `jax/_src/random/threefry2x32.py` (Threefry-2x32 bijective PRNG).

const ROTATIONS_0: [u32; 4] = [13, 15, 26, 6];
const ROTATIONS_1: [u32; 4] = [17, 29, 16, 24];
const KS_PARITY: u32 = 0x1BD11BDA;

/// Runs 20 rounds of Threefry-2x32 on `(key0, key1)` and `(count0, count1)`.
pub fn threefry_2x32(key: [u32; 2], count: [u32; 2]) -> [u32; 2] {
    let ks = [key[0], key[1], key[0] ^ key[1] ^ KS_PARITY];
    let mut x0 = count[0].wrapping_add(ks[0]);
    let mut x1 = count[1].wrapping_add(ks[1]);

    for s in 0..5_usize {
        let rots = if s % 2 == 0 { ROTATIONS_0 } else { ROTATIONS_1 };
        for &r in &rots {
            x0 = x0.wrapping_add(x1);
            x1 = x1.rotate_left(r) ^ x0;
        }
        let s1 = s + 1;
        x0 = x0.wrapping_add(ks[s1 % 3]);
        x1 = x1.wrapping_add(ks[(s1 + 1) % 3]).wrapping_add(s1 as u32);
    }
    [x0, x1]
}

/// Source `_make_rotate_left(uint32)`: `x << d | x >> (32 - d)`.
pub fn rotate_left(x: u32, d: u32) -> u32 {
    x.rotate_left(d % 32)
}

/// Source `apply_round`: one Threefry round on a key/counter pair.
pub fn apply_round(v: [u32; 2], rot: u32) -> [u32; 2] {
    let v0 = v[0].wrapping_add(v[1]);
    let v1 = rotate_left(v[1], rot) ^ v0;
    [v0, v1]
}
