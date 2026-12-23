use jax::docs::notebooks::{
    Common_Gotchas_in_JAX as gotchas, colocated_python, layout, shard_map,
};

#[test]
fn shard_map_notebook_facade_preserves_mesh_collective_and_transform_contracts() {
    let contract = shard_map::notebook_contract();
    assert!(contract.mesh_specs && contract.collectives && contract.vma_checks);
    assert!(contract.composed_transforms && contract.pipeline_descriptors);
    assert!(shard_map::NOTEBOOK_EXPORTS.contains(&"psum_scatter"));
    assert_eq!(
        shard_map::jit_shard_map_order(),
        [shard_map::NotebookTransform::ShardMap, shard_map::NotebookTransform::Jit]
    );
}

#[test]
fn colocated_notebook_facade_preserves_specialization_and_lifecycle_contracts() {
    let contract = colocated_python::notebook_contract();
    assert!(contract.cpu_device_mapping && contract.specialization_specs);
    assert!(contract.object_lifecycle && contract.serialization && contract.asynchronous_calls);
    let descriptor = colocated_python::ColocatedCallDescriptor::new("f", 1, 1, [1, 2]);
    descriptor.validate().unwrap();
    assert!(colocated_python::NOTEBOOK_EXPORTS.contains(&"specialize"));
}

#[test]
fn layout_notebook_facade_preserves_format_and_constraint_descriptors() {
    let contract = layout::notebook_contract();
    assert!(contract.inferred_layouts && contract.committed_formats);
    assert!(contract.layout_constraints && contract.native_lowering_boundary);
    let descriptor = layout::with_layout_constraint(
        3_i32,
        layout::Layout::new(vec![0, 1], None, 0),
    );
    assert_eq!(descriptor.value, 3);
    assert_eq!(descriptor.layout.major_to_minor, vec![0, 1]);
    assert!(layout::Format::<u8>::new(Some(layout::Layout::row_major(1)), Some(1))
        .validate()
        .is_ok());
}

#[test]
fn common_gotchas_facade_preserves_tracing_and_shape_validation() {
    let contract = gotchas::notebook_contract();
    assert!(contract.tracing_and_cache_boundaries && contract.immutable_updates);
    assert!(contract.static_arguments && contract.rusttree_registration);
    assert!(contract.control_flow_tracing && contract.dtype_and_shape_rules);
    assert_eq!(gotchas::validate_vmap_axis_size(&[4, 4], None).unwrap(), 4);
    assert!(gotchas::validate_vmap_axis_size(&[4, 8], None).is_err());
    assert!(gotchas::NOTEBOOK_EXPORTS.contains(&"jnp.at"));
}
