use std::collections::BTreeSet;
use std::sync::Arc;

use num_bigint::BigInt;

use jax::_src::core::{AbstractValueRef, CoreIrValue, ShapedArray, SourceErrorClass};
use jax::_src::dtypes::DType;
use jax::_src::interpreters::pxla::{
    axis_groups_from_spec, batch_spec, check_arg_avals_for_call, tile_aval_nd, untile_aval_nd,
    MeshExecutableInfo,
};
use jax::_src::interpreters::remat::{
    normalize_allow_fwds, reduce_precision, RematForwarding,
};
use jax::_src::partition_spec::{PartitionInput, PartitionSpec};

#[test]
fn mesh_executable_info_validates_topology() {
    let info = MeshExecutableInfo::new(2, 4).unwrap();
    assert_eq!(info.num_replicas, 2);
    assert_eq!(info.num_partitions, 4);
    assert_eq!(info.num_devices, 8);

    assert!(MeshExecutableInfo::new(0, 2).is_err());
    assert!(MeshExecutableInfo::new(2, 0).is_err());
    assert!(MeshExecutableInfo::new(usize::MAX, 2).is_err());
}

#[test]
fn pxla_contracts_preserve_groups_shapes_and_batch_specs() {
    assert_eq!(
        axis_groups_from_spec(&[2, 3], &[0]).unwrap(),
        vec![vec![0, 3], vec![1, 4], vec![2, 5]]
    );
    assert_eq!(
        axis_groups_from_spec(&[2, 3], &[1]).unwrap(),
        vec![vec![0, 1, 2], vec![3, 4, 5]]
    );

    let aval = AbstractValueRef::new(ShapedArray::new(
        vec![BigInt::from(4), BigInt::from(3)],
        DType::Float32,
        false,
    ));
    let tiled = tile_aval_nd(
        &[("x".to_owned(), 2)],
        &[("x".to_owned(), 0)],
        &aval,
    )
    .unwrap();
    assert_eq!(tiled.comparison().unwrap().shape, vec![BigInt::from(2), BigInt::from(3)]);
    let untiled = untile_aval_nd(
        &[("x".to_owned(), 2)],
        &[("x".to_owned(), 0)],
        &tiled,
    )
    .unwrap();
    assert_eq!(untiled.comparison().unwrap().shape, vec![BigInt::from(4), BigInt::from(3)]);

    let spec = PartitionSpec::new(
        vec![PartitionInput::Axis("x".to_owned())],
        BTreeSet::new(),
        BTreeSet::new(),
        None,
    )
    .unwrap();
    let batched = batch_spec(&spec, 2, PartitionInput::Axis("y".to_owned())).unwrap();
    assert_eq!(batched.repr(), "P('x', None, 'y')");
}

#[test]
fn pxla_and_remat_validate_source_contract_errors() {
    let expected = AbstractValueRef::new(ShapedArray::new(
        vec![BigInt::from(2)],
        DType::Float32,
        false,
    ));
    let actual = AbstractValueRef::new(ShapedArray::new(
        vec![BigInt::from(3)],
        DType::Float32,
        false,
    ));
    let error = check_arg_avals_for_call(&[expected], &[actual], &["x"]).unwrap_err();
    assert_eq!(error.source_class(), Some(SourceErrorClass::TypeError));
    assert!(error.to_string().contains("Argument 'x'"));

    assert_eq!(normalize_allow_fwds(2, true).unwrap(), vec![true, true]);
    assert_eq!(
        normalize_allow_fwds(2, RematForwarding::PerOutput(vec![true, false])).unwrap(),
        vec![true, false]
    );
    assert!(normalize_allow_fwds(2, vec![true]).is_err());

    let value: CoreIrValue = Arc::new(7usize);
    assert!(Arc::ptr_eq(&value, &reduce_precision(value.clone())));
}
