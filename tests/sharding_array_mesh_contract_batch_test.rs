use std::collections::BTreeSet;

use jax::_src::array::validate_per_device_array_contract;
use jax::_src::avals::{F32, validate_explicit_mesh_axes};
use jax::_src::core::SourceErrorClass;
use jax::_src::dtypes::DType;
use jax::_src::mesh::{AxisType, Mesh, MeshDevice, MeshDevices};
use jax::_src::mesh_utils::validate_mesh_shape_contract;
use jax::_src::named_sharding::{check_pspec, named_shard_shape};
use jax::_src::partition_spec::{PartitionInput, PartitionSpec};
use jax::_src::sharding::Sharding;
use jax::_src::sharding_impls::{
    SPMDAxisContext, ShardingContext, is_single_device_sharding, make_single_device_sharding,
};
use num_bigint::BigInt;

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct FakeDevice(usize);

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

    fn is_local(&self) -> bool {
        true
    }

    fn device_kind(&self) -> String {
        "cpu".to_owned()
    }

    fn num_cores(&self) -> Option<BigInt> {
        Some(BigInt::from(1))
    }
}

fn mesh(axis_type: AxisType) -> Mesh<FakeDevice> {
    Mesh::new(
        MeshDevices::new(vec![2], vec![FakeDevice(0), FakeDevice(1)]).unwrap(),
        vec!["x".to_owned()],
        Some(&[axis_type]),
    )
    .unwrap()
}

fn spec(axis: &str) -> std::sync::Arc<PartitionSpec> {
    PartitionSpec::new(
        vec![PartitionInput::Axis(axis.to_owned())],
        BTreeSet::new(),
        BTreeSet::new(),
        None,
    )
    .unwrap()
}

#[test]
fn sharding_context_and_single_device_contracts_are_typed() {
    let mesh = mesh(AxisType::Manual);
    let ctx = SPMDAxisContext::new(mesh.clone(), BTreeSet::from(["x".to_owned()]));
    assert_eq!(ctx.mesh.axis_names(), &["x".to_owned()]);
    assert!(ctx.manual_axes.contains("x"));

    ShardingContext::new(2, Some(vec![FakeDevice(0), FakeDevice(1)]), None).unwrap();
    assert_eq!(
        ShardingContext::new(2, Some(vec![FakeDevice(0)]), None)
            .unwrap_err()
            .class,
        SourceErrorClass::AssertionError
    );

    let sharding = make_single_device_sharding(FakeDevice(0), Some("device".to_owned()));
    assert!(is_single_device_sharding(&sharding));
    assert_eq!(sharding.shard_shape(&[4, 5]).unwrap(), vec![4, 5]);
}

#[test]
fn named_sharding_contract_checks_axes_and_per_device_shape() {
    let mesh_value = mesh(AxisType::Auto);
    let x = spec("x");
    check_pspec(&mesh_value, &x).unwrap();
    let sharding = jax::_src::sharding::NamedSharding::new(mesh_value, x.clone(), None).unwrap();
    assert_eq!(named_shard_shape(&sharding, &[8, 3]).unwrap(), vec![4, 3]);

    let bad = spec("missing");
    assert_eq!(
        check_pspec(&mesh(AxisType::Auto), &bad)
            .unwrap_err()
            .source_class(),
        Some(SourceErrorClass::ValueError)
    );
}

#[test]
fn array_and_mesh_metadata_contracts_fail_at_the_boundary() {
    validate_per_device_array_contract(
        &[(&[4, 3][..], DType::Float32), (&[4, 3][..], DType::Float32)],
        &[4, 3],
        DType::Float32,
    )
    .unwrap();
    assert_eq!(
        validate_per_device_array_contract(
            &[(&[4][..], DType::Float64)],
            &[4, 3],
            DType::Float32,
        )
        .unwrap_err()
        .source_class(),
        Some(SourceErrorClass::ValueError)
    );

    validate_mesh_shape_contract(&[2, 2], 4).unwrap();
    assert_eq!(
        validate_mesh_shape_contract(&[3], 2).unwrap_err().class,
        SourceErrorClass::ValueError
    );
}

#[test]
fn aval_dtype_supports_host_shapes_and_explicit_mesh_axes() {
    let aval = F32.shape_usize(&[2, 3]);
    assert_eq!(aval.shape(), &[BigInt::from(2), BigInt::from(3)]);
    assert_eq!(F32.scalar().shape(), &[]);
    validate_explicit_mesh_axes(&["x".to_owned()], &[AxisType::Explicit]).unwrap();
    assert_eq!(
        validate_explicit_mesh_axes(&["x".to_owned()], &[AxisType::Manual])
            .unwrap_err()
            .class,
        SourceErrorClass::ValueError
    );
}
