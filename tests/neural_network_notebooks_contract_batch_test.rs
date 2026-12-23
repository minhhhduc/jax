use jax::docs::notebooks::{
    Neural_Network_and_Data_Loading as mnist,
    neural_network_with_tfds_data as tfds,
    vmapped_log_probs as vmapped,
};

#[test]
fn vmapped_log_probs_preserves_batch_and_staging_contracts() {
    let contract = vmapped::notebook_contract();
    assert!(contract.unbatched_log_prob && contract.explicit_batch_axis);
    assert!(contract.vmap_batching && contract.jit_staging && contract.value_and_grad);
    assert!(contract.static_shape_rng && contract.native_execution_boundary);
    assert_eq!(vmapped::KEY_SHAPE, [2]);
    assert_eq!(vmapped::VmapLogJointContract::default().beta_axis, 0);
    assert_eq!(
        vmapped::VmapLogJointContract::default()
            .validate_beta_batch(&[128], Some(128))
            .unwrap(),
        128
    );
    assert!(vmapped::validate_vmap_axis_size(&[128, 64], None).is_err());
}

#[test]
fn pytorch_data_loading_notebook_preserves_dense_shapes_and_exports() {
    let contract = mnist::notebook_contract();
    assert!(contract.dense_layer_stack && contract.batched_prediction);
    assert!(contract.relu_activation && contract.logsumexp_normalization);
    assert!(contract.one_hot_targets && contract.jit_grad_update && contract.data_loader_boundary);
    let layer = mnist::DenseLayerShape::new(28 * 28, 10);
    assert_eq!(layer.weight_shape(), [10, 784]);
    assert_eq!(layer.bias_shape(), [10]);
    assert!(mnist::NOTEBOOK_EXPORTS.contains(&"torch.utils.data.DataLoader"));
}

#[test]
fn tfds_data_notebook_preserves_provider_and_flattening_contracts() {
    let contract = tfds::notebook_contract();
    assert!(contract.dense_layer_stack && contract.tfds_load_boundary);
    assert!(contract.dataset_as_numpy_boundary && contract.batch_prefetch);
    assert!(contract.jit_grad_update && contract.evaluation_contract);
    let shape = tfds::DatasetShape::new(28, 28, 1, 10);
    assert_eq!(shape.pixels_per_image(), 784);
    assert_eq!(tfds::DATA_DIR, "/tmp/tfds");
    assert!(tfds::NOTEBOOK_EXPORTS.contains(&"tensorflow_datasets.as_numpy"));
}
