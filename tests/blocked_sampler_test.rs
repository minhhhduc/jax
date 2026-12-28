//! Port checks for `jax/_src/blocked_sampler.py` and the PRNG fold-in.

use std::any::Any;
use std::sync::Arc;

use jax::_src::blocked_sampler::{
    KeyGrid, block_bounds, blocked_fold_in, compute_tile_index, num_blocks, sample_block,
};
use jax::_src::core::{CoreIrValue, SourceError};
use jax::_src::random::prng::PrngKey;
use jax::_src::random::threefry2x32::threefry_2x32;
use jax::_src::ndarray_host::{NdArrayValue, NdArrayStorage};

fn source_error(error: jax::_src::core::CoreIrError) -> SourceError {
    match error {
        jax::_src::core::CoreIrError::Source(error) => error,
        other => panic!("expected a source error, got {other:?}"),
    }
}

fn f32_values(value: &CoreIrValue) -> Vec<f32> {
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

#[test]
fn tile_index_and_block_bounds_follow_the_source_math() {
    // 2x2 tiles per block inside a 2x4 tile grid; block (1, 1), tile (0, 1).
    assert_eq!(
        compute_tile_index(&[1, 1], &[2, 2], &[2, 4], &[0, 1]),
        11 // axis 0: (0 + 1*2) * 4; axis 1: (1 + 1*2)
    );
    assert_eq!(num_blocks(10, 4), 3);
    assert_eq!(block_bounds(2, 4, 10), (8, 10));
}

#[test]
fn fold_in_uses_the_threefry_counter() {
    let key = PrngKey::from_seed(42);
    assert_eq!(key.fold_in(7), PrngKey(threefry_2x32(key.0, [0, 7])));
    assert_ne!(key.fold_in(7), key.fold_in(8));
}

#[test]
fn blocked_fold_in_builds_one_key_per_tile() {
    // 16x512 array, 16x256 blocks, 8x128 tiles: 2x2 tiles per block.
    let key = PrngKey::from_seed(0);
    let grid = blocked_fold_in(key, &[16, 512], &[16, 256], &[8, 128], &[0, 0]).unwrap();
    assert_eq!(grid.shape, vec![2, 2]);
    assert_eq!(grid.keys.len(), 4);
    // Row-major tile indices: 0,1,4,5 in a 2x4 tile grid.
    let expected: Vec<PrngKey> = [0u32, 1, 4, 5].into_iter().map(|i| key.fold_in(i)).collect();
    assert_eq!(grid.keys, expected);
    assert_eq!(grid.get(&[1, 1]), Some(key.fold_in(5)));
    assert_eq!(grid.get(&[2, 0]), None);

    // Different blocks fold in different tile indices.
    let other = blocked_fold_in(key, &[16, 512], &[16, 256], &[8, 128], &[0, 1]).unwrap();
    assert_eq!(other.keys, vec![key.fold_in(2), key.fold_in(3), key.fold_in(6), key.fold_in(7)]);

    // Rank mismatches and zero tiles are rejected.
    assert!(source_error(blocked_fold_in(key, &[16], &[16, 256], &[8, 128], &[0, 0]).unwrap_err())
        .message()
        .contains("must have equal length"));
    assert!(source_error(blocked_fold_in(key, &[16, 512], &[16, 256], &[0, 128], &[0, 0]).unwrap_err())
        .message()
        .contains("tile_size entries must be positive"));
}

#[test]
fn sample_block_concatenates_tiles_per_axis() {
    let grid = KeyGrid {
        shape: vec![2, 2],
        keys: vec![
            PrngKey([0, 0]),
            PrngKey([0, 1]),
            PrngKey([0, 2]),
            PrngKey([0, 3]),
        ],
    };
    // Each tile is filled with its counter value.
    let sampler = |key: PrngKey, tile: &[usize]| {
        let size: usize = tile.iter().product();
        let data = vec![key.0[1] as f32; size];
        let dims: Vec<isize> = tile.iter().map(|&dim| dim as isize).collect();
        let array = NdArrayValue::from_vec_f32(data).reshape(&dims).unwrap();
        Ok(Arc::new(array) as CoreIrValue)
    };
    let block = sample_block(sampler, &grid, &[2, 2], &[1, 1]).unwrap();
    assert_eq!(shape_of(&block), vec![2, 2]);
    assert_eq!(f32_values(&block), vec![0.0, 1.0, 2.0, 3.0]);

    let error = sample_block(
        |_, _| unreachable!(),
        &grid,
        &[2],
        &[1],
    )
    .unwrap_err();
    assert!(source_error(error)
        .message()
        .contains("must have equal rank"));
}
