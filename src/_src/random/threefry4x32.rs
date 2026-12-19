//! Port of `jax/_src/random/threefry4x32.py` (true 20-round Threefry-4x32 PRNG).

const KS_PARITY: u32 = 0x1BD11BDA;
const ROTATIONS: [[u32; 2]; 8] = [
    [10, 26],
    [11, 21],
    [13, 27],
    [23, 5],
    [6, 20],
    [17, 11],
    [25, 10],
    [18, 20],
];

/// Runs 20 rounds of Threefry-4x32 on `key` and `count`.
pub fn threefry_4x32(key: [u32; 4], count: [u32; 4]) -> [u32; 4] {
    let ks = [
        key[0],
        key[1],
        key[2],
        key[3],
        key[0] ^ key[1] ^ key[2] ^ key[3] ^ KS_PARITY,
    ];
    let mut x = [
        count[0].wrapping_add(ks[0]),
        count[1].wrapping_add(ks[1]),
        count[2].wrapping_add(ks[2]),
        count[3].wrapping_add(ks[3]),
    ];

    for r in 0..20_usize {
        let [r0, r1] = ROTATIONS[r % 8];
        if r % 2 == 0 {
            x[0] = x[0].wrapping_add(x[1]);
            x[1] = x[1].rotate_left(r0) ^ x[0];
            x[2] = x[2].wrapping_add(x[3]);
            x[3] = x[3].rotate_left(r1) ^ x[2];
        } else {
            x[0] = x[0].wrapping_add(x[3]);
            x[3] = x[3].rotate_left(r0) ^ x[0];
            x[2] = x[2].wrapping_add(x[1]);
            x[1] = x[1].rotate_left(r1) ^ x[2];
        }
        if (r + 1) % 4 == 0 {
            let s = (r + 1) / 4;
            x[0] = x[0].wrapping_add(ks[s % 5]);
            x[1] = x[1].wrapping_add(ks[(s + 1) % 5]);
            x[2] = x[2].wrapping_add(ks[(s + 2) % 5]);
            x[3] = x[3].wrapping_add(ks[(s + 3) % 5]).wrapping_add(s as u32);
        }
    }
    x
}
