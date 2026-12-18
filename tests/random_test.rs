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

#[test]
fn randint_matches_recorded_reference_values() {
    // jax/tests/random_test.py::testPRNGValues (threefry_partitionable=False),
    // random.randint(key(0), (3, 3), 0, 8, dtype='int32').
    let values =
        jax::random::randint(&key(0), 0, 8, &[3, 3], jax::_src::dtypes::DType::Int32).unwrap();
    let host = (&*values as &dyn Any).downcast_ref::<HostArray>().unwrap();
    match host.storage() {
        HostStorage::I32(values) => assert_eq!(values, &vec![2, 1, 3, 6, 1, 5, 6, 3, 4]),
        other => panic!("expected i32 storage, got {other:?}"),
    }

    // Degenerate span returns minval; non-power-of-two spans stay in range.
    let constant =
        jax::random::randint(&key(0), 3, 3, &[4], jax::_src::dtypes::DType::Int32).unwrap();
    let host = (&*constant as &dyn Any)
        .downcast_ref::<HostArray>()
        .unwrap();
    match host.storage() {
        HostStorage::I32(values) => assert_eq!(values, &vec![3, 3, 3, 3]),
        other => panic!("expected i32 storage, got {other:?}"),
    }
    let bounded =
        jax::random::randint(&key(0), 0, 10, &[16], jax::_src::dtypes::DType::Int32).unwrap();
    let host = (&*bounded as &dyn Any).downcast_ref::<HostArray>().unwrap();
    match host.storage() {
        HostStorage::I32(values) => assert!(values.iter().all(|&v| (0..10).contains(&v))),
        other => panic!("expected i32 storage, got {other:?}"),
    }

    // Non-integer dtype is rejected.
    let error =
        jax::random::randint(&key(0), 0, 2, &[1], jax::_src::dtypes::DType::Float32).unwrap_err();
    match error {
        CoreIrError::Source(error) => assert_eq!(error.class(), SourceErrorClass::TypeError),
        other => panic!("unexpected error {other:?}"),
    }
}

#[test]
fn uniform_uses_legacy_mantissa_scaling() {
    let shape = [5usize];
    let samples =
        jax::random::uniform(&key(0), 0.0, 1.0, &shape, jax::_src::dtypes::DType::Float32).unwrap();
    let host = (&*samples as &dyn Any).downcast_ref::<HostArray>().unwrap();
    let f32_values = match host.storage() {
        HostStorage::F32(values) => values.clone(),
        other => panic!("expected f32 storage, got {other:?}"),
    };

    // Recompute the documented legacy transform from the raw bit stream:
    // bitcast((bits >> (32 - 23)) | 0x3f800000) - 1, clamped to [minval, max).
    let raw = jax::random::random_bits(&key(0), 32, &shape).unwrap();
    for (&raw_bits, &value) in u32_data(&raw).iter().zip(f32_values.iter()) {
        let expected = f32::from_bits((raw_bits >> 9) | 0x3f80_0000) - 1.0;
        assert!((value - f64::max(0.0, expected as f64) as f32).abs() <= 1e-7);
        assert!((0.0..1.0).contains(&value));
    }

    // Bounds are applied after scaling.
    let bounded =
        jax::random::uniform(&key(3), 5.0, 6.0, &[4], jax::_src::dtypes::DType::Float32).unwrap();
    let host = (&*bounded as &dyn Any).downcast_ref::<HostArray>().unwrap();
    match host.storage() {
        HostStorage::F32(values) => assert!(values.iter().all(|&v| (5.0..6.0).contains(&v))),
        other => panic!("expected f32 storage, got {other:?}"),
    }

    let error =
        jax::random::uniform(&key(0), 0.0, 1.0, &[1], jax::_src::dtypes::DType::Int32).unwrap_err();
    match error {
        CoreIrError::Source(error) => assert_eq!(error.class(), SourceErrorClass::TypeError),
        other => panic!("unexpected error {other:?}"),
    }
}
