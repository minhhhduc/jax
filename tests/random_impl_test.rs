//! Port of `jax/tests/random_impl_test.py` (Threefry PRNG determinism).

use jax::_src::random::prng::PrngKey;

#[test]
fn threefry_key_split_is_deterministic_and_distinct() {
    let k = PrngKey::from_seed(42);
    let s1 = k.split(2);
    let s2 = k.split(2);
    assert_eq!(s1, s2);
    assert_ne!(s1[0], s1[1]);
}

// Philox vectors from jax/tests/random_impl_test.py.
use jax::_src::core::CoreIrValue;
use jax::Array;

fn u32_data(value: &CoreIrValue) -> Vec<u32> {
    Array::from_core(value.clone())
        .unwrap()
        .to_host::<u32>()
        .unwrap()
        .into_iter()
        .collect()
}

fn shape_of(value: &CoreIrValue) -> Vec<usize> {
    jax::_src::numpy::lax_numpy::shape(value).unwrap()
}

#[test]
fn philox_kernels_match_random123_known_answers() {
    use jax::random::philox::{philox2x32, philox4x32};
    // jax/tests/random_impl_test.py philox KAT vectors (10 rounds).
    assert_eq!(
        philox2x32::hash(0, &[0], &[0]),
        (vec![0xFF1D_AE59], vec![0x6CD1_0DF2])
    );
    assert_eq!(
        philox2x32::hash(0xFFFF_FFFF, &[0xFFFF_FFFF], &[0xFFFF_FFFF]),
        (vec![0x2C3F_628B], vec![0xAB4F_D7AD])
    );
    assert_eq!(
        philox2x32::hash(0x1319_8A2E, &[0x243F_6A88], &[0x85A3_08D3]),
        (vec![0xDD7C_E038], vec![0xF62A_4C12])
    );
    assert_eq!(
        philox4x32::hash(0, 0, &[0], &[0], &[0], &[0]),
        (
            vec![0x6627_E8D5],
            vec![0xE169_C58D],
            vec![0xBC57_AC4C],
            vec![0x9B00_DBD8]
        )
    );
    assert_eq!(
        philox4x32::hash(
            0xFFFF_FFFF,
            0xFFFF_FFFF,
            &[0xFFFF_FFFF],
            &[0xFFFF_FFFF],
            &[0xFFFF_FFFF],
            &[0xFFFF_FFFF]
        ),
        (
            vec![0x408F_276D],
            vec![0x41C8_3B0E],
            vec![0xA20B_C7C6],
            vec![0x6D54_51FD]
        )
    );
    assert_eq!(
        philox4x32::hash(
            0xA409_3822,
            0x299F_31D0,
            &[0x243F_6A88],
            &[0x85A3_08D3],
            &[0x1319_8A2E],
            &[0x0370_7344]
        ),
        (
            vec![0xD16C_FE09],
            vec![0x94FD_CCEB],
            vec![0x5001_E420],
            vec![0x2412_6EA1]
        )
    );
}

#[test]
fn philox_keys_split_and_bits() {
    use jax::random::philox::{philox2x32, philox4x32};

    // Seed mixes both halves through the hash.
    let seeded = philox2x32::key_value_of(philox2x32::seed(0));
    assert_eq!(u32_data(&seeded), vec![0xFF1D_AE59]);
    let seeded4 = philox4x32::key_value_of(philox4x32::seed(0));
    assert_eq!(u32_data(&seeded4), vec![0x6627_E8D5, 0xE169_C58D]);

    // Split appends the key word axis; fold_in stays a single key.
    let split2 = philox2x32::split(&seeded, &[3]).unwrap();
    assert_eq!(shape_of(&split2), vec![3, 1]);
    let split4 = philox4x32::split(&seeded4, &[3]).unwrap();
    assert_eq!(shape_of(&split4), vec![3, 2]);
    let folded = philox2x32::fold_in(&seeded, 7).unwrap();
    assert_eq!(shape_of(&folded), vec![1]);
    let folded4 = philox4x32::fold_in(&seeded4, 7).unwrap();
    assert_eq!(shape_of(&folded4), vec![2]);
    assert_ne!(
        u32_data(&folded4),
        u32_data(&philox4x32::fold_in(&seeded4, 8).unwrap())
    );

    // Random bits: 32-bit draws average around 2**31, 64-bit draws widen.
    let bits = philox2x32::random_bits(&seeded, 32, &[4_000]).unwrap();
    let values = u32_data(&bits);
    let average = values.iter().map(|&value| value as f64).sum::<f64>() / values.len() as f64;
    assert!(
        (average - 2f64.powi(31)).abs() < 3.0e7,
        "philox2x32 mean {average}"
    );
    let wide = philox4x32::random_bits(&seeded4, 64, &[8]).unwrap();
    assert_eq!(
        Array::from_core(wide)
            .unwrap()
            .to_host::<u64>()
            .unwrap()
            .len(),
        8
    );

    let (a, b, c, d) = philox4x32::raw_bits(&seeded4, &[3]).unwrap();
    let combined = philox4x32::random_bits(&seeded4, 32, &[3]).unwrap();
    let expected = u32_data(&a)
        .into_iter()
        .zip(u32_data(&b))
        .zip(u32_data(&c))
        .zip(u32_data(&d))
        .map(|(((a, b), c), d)| a ^ b ^ c ^ d)
        .collect::<Vec<_>>();
    assert_eq!(u32_data(&combined), expected);
    assert_eq!(
        shape_of(&philox2x32::random_bits(&seeded, 8, &[]).unwrap()),
        Vec::<usize>::new()
    );

    // Invalid keys are rejected by shape.
    let bad = philox4x32::key_value_of([1, 2]);
    assert!(philox2x32::split(&bad, &[2]).is_err());
    let ok_for_4 = philox4x32::key_value_of([1, 2]);
    assert!(philox4x32::split(&ok_for_4, &[2]).is_ok());
}
