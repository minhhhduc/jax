use std::collections::BTreeSet;

use jax::_src::mesh::{Mesh, MeshDevice, MeshDevices};
use jax::_src::named_sharding::{
    flatten_spec, flatten_spec_no_none, get_array_mapping, get_non_one_sized_mesh_spec,
    get_replicated_axes, remove_size_one_mesh_axis_from_spec, strip_trailing_nones,
};
use jax::_src::partition_spec::{Partition, PartitionInput, PartitionSpec};
use jax::_src::sharding::{NamedSharding, Sharding, SingleDeviceSharding};
use jax::_src::sharding_impls::{
    _slice_as_tuple, UNSPECIFIED, explode_superdims, is_unspecified, strides_for_sizes,
    unflatten_array, unflatten_superdims, validate_partition_spec_resources,
};
use num_bigint::BigInt;

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct FakeDevice {
    id: i64,
    local: bool,
}

impl MeshDevice for FakeDevice {
    fn id(&self) -> BigInt {
        BigInt::from(self.id)
    }
    fn platform(&self) -> String {
        "cpu".to_owned()
    }
    fn process_index(&self) -> BigInt {
        BigInt::from(if self.local { 0 } else { 1 })
    }
    fn device_kind(&self) -> String {
        "cpu".to_owned()
    }
    fn is_local(&self) -> bool {
        self.local
    }
    fn num_cores(&self) -> Option<BigInt> {
        Some(BigInt::from(1))
    }
}

#[test]
fn single_device_sharding_reports_expected_metadata() {
    let s = SingleDeviceSharding::new(
        FakeDevice { id: 0, local: true },
        Some("device".to_owned()),
    );
    assert_eq!(s.num_devices(), 1);
    assert_eq!(s.memory_kind(), Some("device"));
    assert_eq!(s.device().id, 0);
    assert!(s.is_fully_replicated());
    assert!(s.is_fully_addressable());
    assert_eq!(s.shard_shape(&[4, 8]).unwrap(), vec![4, 8]);
    let s2 = s.with_memory_kind(Some("pinned_host".to_owned()));
    assert_eq!(s2.memory_kind(), Some("pinned_host"));
}

#[test]
fn single_device_sharding_respects_process_addressability() {
    let remote = SingleDeviceSharding::new(FakeDevice { id: 1, local: false }, None);
    assert!(!remote.is_fully_addressable());
}

#[test]
fn named_sharding_computes_shard_shape_and_validates_axes() {
    let devices =
        MeshDevices::new(
            vec![2, 2],
            (0..4)
                .map(|id| FakeDevice { id, local: true })
                .collect(),
        )
        .expect("dense grid");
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

    let mixed_devices = MeshDevices::new(
        vec![2],
        vec![
            FakeDevice { id: 0, local: true },
            FakeDevice { id: 1, local: false },
        ],
    )
    .unwrap();
    let mixed_mesh = Mesh::new(mixed_devices, vec!["x".to_owned()], None).unwrap();
    let mixed_spec = PartitionSpec::new(vec![], BTreeSet::new(), BTreeSet::new(), None).unwrap();
    let mixed_sharding = NamedSharding::new(mixed_mesh, mixed_spec, None).unwrap();
    assert!(!mixed_sharding.is_fully_addressable());

    let bad_spec = PartitionSpec::new(
        vec![PartitionInput::Axis("missing".to_owned())],
        BTreeSet::new(),
        BTreeSet::new(),
        None,
    )
    .unwrap();
    assert!(NamedSharding::new(mesh, bad_spec, None).is_err());

    let empty_mesh = Mesh::new(
        MeshDevices::new(vec![0], Vec::<FakeDevice>::new()).unwrap(),
        vec!["x".to_owned()],
        None,
    )
    .unwrap();
    let empty_spec = PartitionSpec::new(
        vec![PartitionInput::Axis("x".to_owned())],
        BTreeSet::new(),
        BTreeSet::new(),
        None,
    )
    .unwrap();
    let empty_sharding = NamedSharding::new(empty_mesh, empty_spec, None).unwrap();
    assert!(empty_sharding.shard_shape(&[8]).is_err());
}

#[test]
fn axis_resources_contracts_reject_unconstrained_and_duplicate_axes() {
    let duplicate = PartitionSpec::new(
        vec![
            PartitionInput::Axis("x".to_owned()),
            PartitionInput::Axis("x".to_owned()),
        ],
        BTreeSet::new(),
        BTreeSet::new(),
        None,
    )
    .unwrap();
    let duplicate_error =
        validate_partition_spec_resources(&duplicate, "in_shardings", false).unwrap_err();
    assert_eq!(
        duplicate_error.class(),
        jax::_src::core::SourceErrorClass::Exception
    );
    assert!(duplicate_error.message().contains("duplicate entries"));

    let unconstrained = PartitionSpec::new(
        vec![PartitionInput::Unconstrained],
        BTreeSet::new(),
        BTreeSet::new(),
        None,
    )
    .unwrap();
    assert!(validate_partition_spec_resources(&unconstrained, "out_shardings", false).is_err());
    assert!(validate_partition_spec_resources(&unconstrained, "out_shardings", true).is_ok());
}

#[test]
fn named_sharding_validates_spec_resource_contracts() {
    let devices = MeshDevices::new(
        vec![2, 2],
        (0..4)
            .map(|id| FakeDevice { id, local: true })
            .collect(),
    )
    .unwrap();
    let mesh = Mesh::new(devices, vec!["x".to_owned(), "y".to_owned()], None).unwrap();

    let duplicate = PartitionSpec::new(
        vec![
            PartitionInput::Axis("x".to_owned()),
            PartitionInput::Axis("x".to_owned()),
        ],
        BTreeSet::new(),
        BTreeSet::new(),
        None,
    )
    .unwrap();
    let duplicate_error = NamedSharding::new(mesh.clone(), duplicate, None).unwrap_err();
    assert_eq!(duplicate_error.source_class(), Some(jax::_src::core::SourceErrorClass::Exception));
    assert!(duplicate_error.to_string().contains("duplicate entries"));

    let explicit_mesh = Mesh::new(
        mesh.devices().clone(),
        mesh.axis_names().to_vec(),
        Some(&[jax::_src::mesh::AxisType::Explicit; 2]),
    )
    .unwrap();
    let unconstrained = PartitionSpec::new(
        vec![PartitionInput::Unconstrained],
        BTreeSet::new(),
        BTreeSet::new(),
        None,
    )
    .unwrap();
    assert!(NamedSharding::new(explicit_mesh.clone(), unconstrained, None).is_err());

    let unreduced = PartitionSpec::new(
        vec![PartitionInput::None],
        ["x".to_owned()].into_iter().collect(),
        BTreeSet::new(),
        None,
    )
    .unwrap();
    assert!(NamedSharding::new(mesh.clone(), unreduced.clone(), None).is_err());
    assert!(NamedSharding::new(explicit_mesh, unreduced, None).is_ok());

    let manual_mesh = Mesh::new(
        MeshDevices::new(
            vec![2],
            vec![FakeDevice { id: 0, local: true }, FakeDevice { id: 1, local: true }],
        )
        .unwrap(),
        vec!["x".to_owned()],
        Some(&[jax::_src::mesh::AxisType::Manual]),
    )
    .unwrap();
    let manual_spec = PartitionSpec::new(
        vec![PartitionInput::Axis("x".to_owned())],
        BTreeSet::new(),
        BTreeSet::new(),
        None,
    )
    .unwrap();
    let manual = NamedSharding::new(manual_mesh, manual_spec, None).unwrap();
    assert_eq!(manual.shard_shape(&[3]).unwrap(), vec![3]);

    let one_mesh = Mesh::new(
        MeshDevices::new(vec![1], vec![FakeDevice { id: 0, local: true }]).unwrap(),
        vec!["x".to_owned()],
        None,
    )
    .unwrap();
    let one = NamedSharding::new(
        one_mesh,
        PartitionSpec::new(
            vec![PartitionInput::Axis("x".to_owned())],
            BTreeSet::new(),
            BTreeSet::new(),
            None,
        )
        .unwrap(),
        None,
    )
    .unwrap();
    assert!(one.is_fully_replicated());
    assert_eq!(one.shard_shape(&[3]).unwrap(), vec![3]);
    assert!(one.check_compatible_aval(&[]).is_err());
}

#[test]
fn sharding_impls_host_assignment_contracts_round_trip() {
    assert_eq!(strides_for_sizes(&[2, 3, 4]).unwrap(), [12, 4, 1]);
    let dims = unflatten_superdims(&[0, 1, 2, 3, 4, 5]).unwrap();
    assert_eq!(dims, [(6, 1)]);
    let error = unflatten_superdims(&[1]).expect_err("invalid assignment");
    assert_eq!(
        error.class,
        jax::_src::core::SourceErrorClass::AssertionError
    );
    assert_eq!(explode_superdims(&[2, 3], &dims).unwrap(), [(2, 3), (3, 1)]);
    assert_eq!(
        unflatten_array(
            &[("x".to_owned(), 2), ("y".to_owned(), 3)],
            &[0, 1, 2, 3, 4, 5],
        )
        .unwrap(),
        ["x", "y"]
    );
    assert_eq!(_slice_as_tuple(Some(1), Some(4), None).unwrap(), (Some(1), Some(4)));
    assert!(_slice_as_tuple(Some(1), Some(4), Some(2)).is_err());
}

#[test]
fn sharding_unspecified_helper_recognizes_none_and_sentinel() {
    assert!(is_unspecified::<u8>(None));
    assert!(is_unspecified(Some(&UNSPECIFIED)));
    assert!(!is_unspecified(Some(&7_u8)));
}

#[test]
fn named_sharding_helper_contracts_preserve_partition_metadata() {
    let mesh = Mesh::new(
        MeshDevices::new(
            vec![1, 2],
            vec![FakeDevice { id: 0, local: true }, FakeDevice { id: 1, local: true }],
        )
        .unwrap(),
        vec!["x".to_owned(), "y".to_owned()],
        None,
    )
    .unwrap();
    let spec = PartitionSpec::new(
        vec![
            PartitionInput::Axes(vec!["x".to_owned(), "y".to_owned()]),
            PartitionInput::None,
        ],
        BTreeSet::new(),
        BTreeSet::new(),
        None,
    )
    .unwrap();
    assert_eq!(strip_trailing_nones(&spec).len(), 1);
    assert_eq!(flatten_spec(&spec).len(), 3);
    assert_eq!(flatten_spec_no_none(&spec).len(), 2);
    assert_eq!(get_array_mapping(&spec).get("x"), Some(&0));
    assert!(get_replicated_axes(&spec, &mesh).is_empty());

    let reduced = remove_size_one_mesh_axis_from_spec(&spec, &mesh).unwrap();
    assert_eq!(reduced.partitions(), &[Partition::Axis("y".to_owned()), Partition::None]);
    let (filtered_mesh, filtered_spec) = get_non_one_sized_mesh_spec(&mesh, &spec).unwrap();
    assert_eq!(filtered_mesh.axis_names(), &["y"]);
    assert_eq!(filtered_spec.partitions(), reduced.partitions());
}
