use jax::docs::docs_notebooks as docs;

#[test]
fn docs_notebooks_directory_contract_covers_all_active_children() {
    let contract = docs::docs_notebooks_contract();
    assert!(contract.common_gotchas && contract.custom_derivatives);
    assert!(contract.custom_interpreters && contract.autodiff_remat);
    assert!(contract.cute_dsl && contract.shard_map);
    assert_eq!(docs::DOCS_NOTEBOOKS.len(), 6);
    assert!(docs::docs_notebooks_exported("custom_jvp"));
    assert!(docs::docs_notebooks_exported("Primitive.bind"));
    assert!(docs::docs_notebooks_exported("cute.kernel"));
}

#[test]
fn docs_notebooks_reuses_each_source_facade_contract() {
    assert!(docs::Common_Gotchas_in_JAX::notebook_contract().rusttree_registration);
    assert!(docs::Custom_derivative_rules_for_Python_code::notebook_contract().custom_jvp);
    assert!(docs::Writing_custom_interpreters_in_Jax::notebook_contract().primitive_registry);
    assert!(docs::autodiff_remat::notebook_contract().nested_checkpointing);
    assert!(docs::cute_dsl_jax::notebook_contract().native_cuda_boundary);
    assert!(docs::shard_map::notebook_contract().collectives);
}

#[test]
fn docs_notebooks_frontend_examples_keep_shared_contracts() {
    let jvp = docs::Custom_derivative_rules_for_Python_code::custom_jvp(|x: f64| x * x)
        .defjvp(|x: f64, dx: f64| (x * x, 2.0 * x * dx));
    assert_eq!(jvp.call_jvp(3.0, 2.0).unwrap(), (9.0, 12.0));

    let tensor = docs::cute_dsl_jax::CuteTensor::new(vec![1, 128, 4], docs::cute_dsl_jax::DType::Float32);
    let launch = docs::cute_dsl_jax::launch_vector_add(7, &tensor, &tensor, &tensor).unwrap();
    assert_eq!(launch.grid, [4, 1, 1]);
    assert_eq!(launch.block, [128, 1, 1]);

    assert_eq!(
        docs::shard_map::jit_shard_map_order(),
        [
            docs::shard_map::NotebookTransform::ShardMap,
            docs::shard_map::NotebookTransform::Jit,
        ]
    );
}
