//! Port checks for the `jax/_src/pallas/mosaic/random.py` helpers.

use std::any::Any;
use std::sync::Arc;

use jax::_src::core::{CoreIrValue, SourceError};
use jax::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
use jax::_src::pallas::core::GridAxis;
use jax::_src::pallas::mosaic::random::{
    fold_in, random_bits, sample_block, seed_func, stateful_fold_in_error, to_pallas_key,
};
use jax::_src::random::prng::PrngKey;
use jax::_src::random::threefry2x32::{apply_round, rotate_left, threefry_2x32};

fn source_error(error: jax::_src::core::CoreIrError) -> SourceError {
    match error {
        jax::_src::core::CoreIrError::Source(error) => error,
        other => panic!("expected a source error, got {other:?}"),
    }
}

fn f32_data(value: &CoreIrValue) -> Vec<f32> {
    let host = (&**value as &dyn Any)
        .downcast_ref::<NdArrayValue>()
        .expect("host array");
    match host.storage() {
        NdArrayStorage::F32(values) => values.clone(),
        other => panic!("expected f32 storage, got {other:?}"),
    }
}

fn shape_of(value: &CoreIrValue) -> Vec<usize> {
    (&**value as &dyn Any)
        .downcast_ref::<NdArrayValue>()
        .expect("host array")
        .shape()
        .to_vec()
}

fn sampler(key: PrngKey, tile: &[usize]) -> Result<CoreIrValue, jax::_src::core::CoreIrError> {
    let size: usize = tile.iter().product();
    let data = vec![key.0[1] as f32; size];
    let dims: Vec<isize> = tile.iter().map(|&dim| dim as isize).collect();
    let array = NdArrayValue::from_vec_f32(data).reshape(&dims).unwrap();
    Ok(Arc::new(array) as CoreIrValue)
}

#[test]
fn rounds_and_fold_in_follow_threefry() {
    assert_eq!(rotate_left(0x8000_0001, 1), 0x0000_0003);
    let (v0, v1) = (1u32, 2u32);
    assert_eq!(
        apply_round([v0, v1], 13),
        [v0.wrapping_add(v1), v0.wrapping_add(v1) ^ v1.rotate_left(13)]
    );

    let key = [10u32, 20u32];
    let mixed = fold_in(key, 7);
    assert_eq!(mixed, apply_round([10, 27], 13));
    assert_ne!(fold_in(key, 7), fold_in(key, 8));

    // The seeded key broadcasts the seed into both words.
    assert_eq!(seed_func(5), [5, 5]);
    assert_eq!(seed_func(-1), [u32::MAX, u32::MAX]);

    // The PRNG helper matches the threefry counter form.
    assert_eq!(PrngKey(key).fold_in(3), PrngKey(threefry_2x32(key, [0, 3])));
}

#[test]
fn sample_block_uses_program_ids_or_an_explicit_index() {
    let total = [16, 512];
    let block = [16, 256];
    let tile = [8, 128];

    let out = sample_block(sampler, [0, 0], &block, &tile, &total, Some(&[0, 0])).unwrap();
    assert_eq!(shape_of(&out), vec![16, 256]);
    let values = f32_data(&out);
    // Tile keys fold in tile indices 0, 1, 4, 5; every tile is uniform.
    let word = |index: u32| PrngKey([0, 0]).fold_in(index).0[1] as f32;
    let mut expected: Vec<f32> = Vec::new();
    for row_tile in 0..2u32 {
        let left = word(row_tile * 4);
        let right = word(row_tile * 4 + 1);
        for _row in 0..8 {
            expected.extend(std::iter::repeat_n(left, 128));
            expected.extend(std::iter::repeat_n(right, 128));
        }
    }
    assert_eq!(values, expected);

    // Without an explicit index the program ids from the grid env are used.
    let context = jax::_src::pallas::core::PallasGridContext {
        grid: vec![
            jax::_src::pallas::core::GridMappingDim::Static(1),
            jax::_src::pallas::core::GridMappingDim::Static(4),
        ],
        mapped_dims: Vec::new(),
    };
    jax::_src::pallas::core::with_grid_context(context, || {
        jax::_src::pallas::core::grid_env(
            vec![GridAxis::concrete(0, 1), GridAxis::concrete(1, 4)],
            || {
                let out = sample_block(sampler, [0, 0], &block, &tile, &total, None).unwrap();
                let values = f32_data(&out);
                let first = PrngKey([0, 0]).fold_in(2).0[1] as f32;
                assert_eq!(values[0], first);
            },
        );
    });

    // Rank mismatch reports the source message.
    let error = sample_block(sampler, [0, 0], &[16], &[8, 128], &total, Some(&[0])).unwrap_err();
    assert!(source_error(error)
        .message()
        .contains("block_size (1) and tile_size (2) must have the same length."));
}

#[test]
fn stateful_and_key_conversion_helpers_report_boundaries() {
    assert!(source_error(random_bits(16).unwrap_err())
        .message()
        .contains("Bit width must be 32"));
    assert!(source_error(random_bits(32).unwrap_err())
        .message()
        .contains("stateful prng_seed/random_bits primitives"));
    assert!(to_pallas_key()
        .to_string()
        .contains("typed PRNG key registry"));
    assert!(stateful_fold_in_error()
        .to_string()
        .contains("stateful Pallas keys do not support fold_in"));
}
