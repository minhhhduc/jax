use jax::_src::op_shardings::{
    DimSlice, HloSharding, OpShardingSubgroupType, are_hlo_shardings_equal,
    get_num_ways_dim_sharded, op_sharding_to_indices,
};

#[test]
fn replicated_sharding_indices_and_equality() {
    let r1 = HloSharding::replicated(2);
    let r2 = HloSharding::replicated(4);
    assert!(are_hlo_shardings_equal(&r1, &r2));
    assert_eq!(get_num_ways_dim_sharded(&r1).unwrap(), (vec![], 1));
    assert_eq!(
        op_sharding_to_indices(&r1, &[4, 6], 2).unwrap(),
        vec![vec![DimSlice::FULL; 2], vec![DimSlice::FULL; 2]]
    );
}

#[test]
fn tiled_sharding_with_replication_maps_devices_to_slices() {
    let s = HloSharding::tiled(
        vec![2, 1, 2],
        vec![0, 1, 2, 3],
        vec![OpShardingSubgroupType::Replicated],
        false,
    );
    assert_eq!(get_num_ways_dim_sharded(&s).unwrap(), (vec![2, 1], 2));
    let idxs = op_sharding_to_indices(&s, &[8, 4], 4).unwrap();
    assert_eq!(idxs[0], vec![DimSlice::range(0, 4), DimSlice::FULL]);
    assert_eq!(idxs[1], vec![DimSlice::range(0, 4), DimSlice::FULL]);
    assert_eq!(idxs[2], vec![DimSlice::range(4, 8), DimSlice::FULL]);
    assert_eq!(idxs[3], vec![DimSlice::range(4, 8), DimSlice::FULL]);
}

#[test]
fn op_shardings_contract_surface_handles_replication_and_validation() {
    let replicated = HloSharding::replicated(1);
    assert!(jax::_src::op_shardings::is_hlo_sharding_replicated(&replicated));

    let tiled = HloSharding::tiled(vec![2], vec![0, 1], vec![], false);
    let error = op_sharding_to_indices(&tiled, &[3], 2).unwrap_err();
    assert!(error.to_string().contains("evenly divisible"));
}

#[test]
fn malformed_native_sharding_descriptors_are_rejected_before_slicing() {
    let missing_dimensions = HloSharding::tiled(
        vec![],
        vec![0],
        vec![OpShardingSubgroupType::Replicated],
        false,
    );
    assert!(get_num_ways_dim_sharded(&missing_dimensions).is_err());

    let extra_devices = HloSharding::tiled(vec![2], vec![0, 1, 2], vec![], false);
    assert!(op_sharding_to_indices(&extra_devices, &[8], 3).is_err());
}
