use std::collections::BTreeSet;

use jax::_src::mesh::{Mesh, MeshDevice, MeshDevices};
use jax::_src::partition_spec::{PartitionInput, PartitionSpec};
use jax::_src::sharding::{NamedSharding, Sharding, SingleDeviceSharding};
use num_bigint::BigInt;

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct FakeDevice(i64);

impl MeshDevice for FakeDevice {
    fn id(&self) -> BigInt {
        BigInt::from(self.0)
    }
    fn platform(&self) -> String {
        "cpu".to_owned()
    }
    fn process_index(&self) -> BigInt {
        BigInt::from(0)
    }
    fn device_kind(&self) -> String {
        "cpu".to_owned()
    }
    fn is_local(&self) -> bool {
        true
    }
    fn num_cores(&self) -> Option<BigInt> {
        Some(BigInt::from(1))
    }
}

#[test]
fn single_device_sharding_reports_expected_metadata() {
    let s = SingleDeviceSharding::new("cpu:0", Some("device".to_owned()));
    assert_eq!(s.num_devices(), 1);
    assert_eq!(s.memory_kind(), Some("device"));
    assert_eq!(s.device(), &"cpu:0");
    assert!(s.is_fully_replicated());
    assert!(s.is_fully_addressable());
    assert_eq!(s.shard_shape(&[4, 8]).unwrap(), vec![4, 8]);
    let s2 = s.with_memory_kind(Some("pinned_host".to_owned()));
    assert_eq!(s2.memory_kind(), Some("pinned_host"));
}

#[test]
fn named_sharding_computes_shard_shape_and_validates_axes() {
    let devices =
        MeshDevices::new(vec![2, 2], (0..4).map(FakeDevice).collect()).expect("dense grid");
    let mesh = Mesh::new(devices, vec!["x".to_owned(), "y".to_owned()], None).unwrap();

    let spec = PartitionSpec::new(
        vec![PartitionInput::Axis("x".to_owned()), PartitionInput::None],
        BTreeSet::new(),
        BTreeSet::new(),
        None,
    )
    .unwrap();
    let sharding = NamedSharding::new(mesh.clone(), spec, None).unwrap();
    assert_eq!(sharding.num_devices(), 4);
    assert!(!sharding.is_fully_replicated());
    assert_eq!(sharding.shard_shape(&[8, 6]).unwrap(), vec![4, 6]);
    assert!(sharding.shard_shape(&[3, 6]).is_err());

    let replicated_spec =
        PartitionSpec::new(vec![], BTreeSet::new(), BTreeSet::new(), None).unwrap();
    let replicated = NamedSharding::new(mesh.clone(), replicated_spec, None).unwrap();
    assert!(replicated.is_fully_replicated());
    assert_eq!(replicated.shard_shape(&[8, 6]).unwrap(), vec![8, 6]);

    let bad_spec = PartitionSpec::new(
        vec![PartitionInput::Axis("missing".to_owned())],
        BTreeSet::new(),
        BTreeSet::new(),
        None,
    )
    .unwrap();
    assert!(NamedSharding::new(mesh, bad_spec, None).is_err());
}
