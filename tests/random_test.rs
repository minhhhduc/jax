use std::any::Any;
use std::sync::Arc;

use jax::_src::core::{CoreIrError, CoreIrValue, SourceErrorClass};
use jax::_src::host_array::{HostArray, HostStorage};
use jax::random::threefry2x32 as fry;

fn u32_data(value: &CoreIrValue) -> Vec<u32> {
    let host = (&**value as &dyn Any)
        .downcast_ref::<HostArray>()
        .expect("expected HostArray");
    match host.storage() {
        HostStorage::U32(values) => values.clone(),
        other => panic!("expected u32 storage, got {other:?}"),
    }
}

fn shape_of(value: &CoreIrValue) -> Vec<usize> {
    let host = (&**value as &dyn Any)
        .downcast_ref::<HostArray>()
        .expect("expected HostArray");
    host.shape().to_vec()
}

fn key(seed: i32) -> CoreIrValue {
    jax::random::random_seed(&(Arc::new(HostArray::from_vec_i32(vec![seed])) as CoreIrValue))
        .unwrap()
}

#[test]
fn threefry_kernel_matches_random123_known_answers() {
    // KATs from jax/tests/random_test.py::testThreefry2x32.
    assert_eq!(
        fry::hash_pair(0, 0, &[0], &[0]),
        (vec![0x6b20_0159], vec![0x99ba_4efe])
    );
    let max = u32::MAX;
    assert_eq!(
        fry::hash_pair(max, max, &[max], &[max]),
        (vec![0x1cb9_96fc], vec![0xbb00_2be7])
    );
    assert_eq!(
        fry::hash_pair(0x1319_8a2e, 0x0370_7344, &[0x243f_6a88], &[0x85a3_08d3]),
        (vec![0xc492_3a9c], vec![0x483d_f7a0])
    );
}

#[test]
fn random_seed_lays_out_keys_as_seed_plus_trailing_pair() {
    let seeded =
        jax::random::random_seed(&(Arc::new(HostArray::from_vec_i32(vec![0, 5])) as CoreIrValue))
            .unwrap();
    assert_eq!(shape_of(&seeded), vec![2, 2]);
    assert_eq!(u32_data(&seeded), vec![0, 0, 0, 5]);
    assert_eq!(jax::random::keys_shape(&seeded).unwrap(), vec![2]);
    assert_eq!(jax::random::key_shape(), &[2]);

    // Large seeds are split into high/low halves.
    let large = jax::random::random_seed(
        &(Arc::new(HostArray::from_vec_i64(vec![0x1_0000_0002])) as CoreIrValue),
    )
    .unwrap();
    assert_eq!(u32_data(&large), vec![1, 2]);

    // Non-integer seeds are rejected.
    let error =
        jax::random::random_seed(&(Arc::new(HostArray::from_vec_f32(vec![1.5])) as CoreIrValue))
            .unwrap_err();
    match error {
        CoreIrError::Source(error) => {
            assert_eq!(error.class(), SourceErrorClass::TypeError);
            assert!(error.message().contains("PRNG key seed must be an integer"));
        }
        other => panic!("unexpected error {other:?}"),
    }
}

#[test]
fn threefry_split_matches_recorded_reference_values() {
    // jax/tests/random_test.py::testPRNGValues (threefry_partitionable=False).
    let derived = jax::random::split(&key(0), &[4]).unwrap();
    assert_eq!(shape_of(&derived), vec![4, 2]);
    assert_eq!(
        u32_data(&derived),
        vec![
            2285895361, 1501764800, 1518642379, 4090693311, 433833334, 4221794875, 839183663,
            3740430601
        ]
    );

    let folded = jax::random::fold_in(&key(0), 4).unwrap();
    assert_eq!(u32_data(&folded), vec![2285895361, 433833334]);

    // Splits are deterministic and distinct.
    let again = jax::random::split(&key(0), &[4]).unwrap();
    assert_eq!(u32_data(&derived), u32_data(&again));
    let other_seed = jax::random::split(&key(1), &[4]).unwrap();
    assert_ne!(u32_data(&derived), u32_data(&other_seed));

    // shape=() produces a single key.
    let single = jax::random::split(&key(0), &[]).unwrap();
    assert_eq!(shape_of(&single), vec![2]);
}

#[test]
fn random_bits_shapes_and_widths() {
    let k = key(0);
    let bits32 = jax::random::random_bits(&k, 32, &[3]).unwrap();
    assert_eq!(shape_of(&bits32), vec![3]);
    assert_eq!(u32_data(&bits32).len(), 3);

    let bits64 = jax::random::random_bits(&k, 64, &[2, 2]).unwrap();
    assert_eq!(shape_of(&bits64), vec![2, 2]);
    let host = (&*bits64 as &dyn Any).downcast_ref::<HostArray>().unwrap();
    match host.storage() {
        HostStorage::U64(values) => assert_eq!(values.len(), 4),
        other => panic!("expected u64 storage, got {other:?}"),
    }

    let bits8 = jax::random::random_bits(&k, 8, &[5]).unwrap();
    assert_eq!(shape_of(&bits8), vec![5]);

    // Different widths consume different streams but stay deterministic.
    let again = jax::random::random_bits(&k, 32, &[3]).unwrap();
    assert_eq!(u32_data(&bits32), u32_data(&again));
    assert_ne!(
        u32_data(&bits32),
        u32_data(&jax::random::random_bits(&k, 32, &[4]).unwrap())[..3]
    );

    let error = jax::random::random_bits(&k, 12, &[1]).unwrap_err();
    match error {
        CoreIrError::Source(error) => assert_eq!(error.class(), SourceErrorClass::TypeError),
        other => panic!("unexpected error {other:?}"),
    }
}

#[test]
fn invalid_keys_are_rejected() {
    let bad_shape = Arc::new(HostArray::from_vec_u32(vec![1, 2, 3, 4])) as CoreIrValue;
    assert!(jax::random::split(&bad_shape, &[2]).is_err());

    let bad_dtype = Arc::new(HostArray::from_vec_i32(vec![1, 2])) as CoreIrValue;
    let error = jax::random::split(&bad_dtype, &[2]).unwrap_err();
    match error {
        CoreIrError::Source(error) => assert_eq!(error.class(), SourceErrorClass::TypeError),
        other => panic!("unexpected error {other:?}"),
    }

    assert_eq!(
        jax::random::base_arr_shape_to_keys_shape(&[5, 2]),
        Some(vec![5])
    );
    assert_eq!(jax::random::base_arr_shape_to_keys_shape(&[5]), None);
}
