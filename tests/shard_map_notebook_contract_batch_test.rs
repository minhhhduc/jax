use std::collections::BTreeSet;

use jax::_src::core::SourceErrorClass;
use jax::_src::lax::parallel::AxisName;
use jax::_src::mesh::{AbstractMesh, AxisType};
use jax::_src::partition_spec::{PartitionInput, PartitionSpec};
use jax::_src::shard_map::SpecErrorType;
use jax::_src::shard_map_notebook::{
    all_gather_contract, jit_shard_map_order, pipeline_shape, pcast_contract,
    ppermute_contract, psum_contract, psum_scatter_contract, shard_map_contract,
    validate_collective_groups, NotebookCollective, NotebookTransform,
};

fn spec(axis: Option<&str>) -> std::sync::Arc<PartitionSpec> {
    PartitionSpec::new(
        axis.map(|name| vec![PartitionInput::Axis(name.to_owned())])
            .unwrap_or_default(),
        BTreeSet::new(),
        BTreeSet::new(),
        None,
    )
    .unwrap()
}

fn mesh() -> AbstractMesh {
    AbstractMesh::new(
        vec![4.into(), 2.into()],
        vec!["i".to_owned(), "j".to_owned()],
        Some(&[AxisType::Explicit, AxisType::Explicit]),
        None,
    )
    .unwrap()
}

#[test]
fn notebook_shard_map_specs_and_shapes_cross_the_frontend_boundary() {
    let mesh = mesh();
    let input = spec(Some("i"));
    let output = spec(Some("i"));
    let contract = shard_map_contract(
        &mesh,
        Some(&[&*input]),
        &[&*output],
        &BTreeSet::new(),
        true,
    )
    .unwrap();
    assert_eq!(contract.manual_axes, BTreeSet::from(["i".to_owned(), "j".to_owned()]));
    contract
        .validate_shapes(SpecErrorType::Input, &[&*input], &[&[8]], &[4, 2])
        .unwrap();
    assert_eq!(
        contract
            .validate_shapes(SpecErrorType::Input, &[&*input], &[&[7]], &[4, 2])
            .unwrap_err()
            .source_class(),
        Some(SourceErrorClass::ValueError)
    );
}

#[test]
fn collective_descriptors_preserve_shape_and_permutation_contracts() {
    assert_eq!(psum_contract("i", 4).unwrap().kind, NotebookCollective::Psum);
    let (gather, shape) = all_gather_contract("i", &[2, 3], 0, 4, true).unwrap();
    assert_eq!(gather.kind, NotebookCollective::AllGather);
    assert_eq!(shape, vec![8, 3]);
    let (scatter, shape) = psum_scatter_contract("i", &[8, 3], 0, 4, true).unwrap();
    assert_eq!(scatter.kind, NotebookCollective::PsumScatter);
    assert_eq!(shape, vec![2, 3]);
    ppermute_contract("i", 4, &[(0, 1), (1, 2)]).unwrap();
    assert_eq!(
        ppermute_contract("i", 4, &[(0, 1), (0, 2)]).unwrap_err().source_class(),
        Some(SourceErrorClass::ValueError)
    );
    assert!(pcast_contract("i", "invarying", "varying").is_ok());
}

#[test]
fn collectives_and_composed_transform_order_match_notebook_contract() {
    validate_collective_groups(&[AxisName::named("i")], Some(&[vec![0, 1]])).unwrap();
    assert_eq!(
        jit_shard_map_order(),
        [NotebookTransform::ShardMap, NotebookTransform::Jit]
    );
    let pipeline = pipeline_shape(6, 2, 32, 8).unwrap();
    assert_eq!(pipeline.layers_per_stage, 3);
    assert_eq!(pipeline.microbatches_per_stage, 2);
    assert_eq!(
        pipeline_shape(5, 2, 32, 8).unwrap_err().source_class(),
        Some(SourceErrorClass::ValueError)
    );
}
