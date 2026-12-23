use jax::docs::jax_example_libraries as docs;

#[test]
fn jax_example_libraries_readme_contract_is_complete() {
    let contract = docs::jax_example_libraries_contract();
    assert!(contract.stax_networks && contract.optimizer_triples);
    assert_eq!(docs::JAX_EXAMPLE_LIBRARIES_DOCS, &["README.md"]);
    assert!(docs::jax_example_libraries_exported("jax.example_libraries.stax.serial"));
    assert!(docs::jax_example_libraries_exported("jax.example_libraries.optimizers.momentum"));
}

#[test]
fn jax_example_libraries_reuses_stax_and_optimizer_contracts() {
    let dense = docs::stax::Dense(4).unwrap();
    let network = docs::stax::serial(&[dense, docs::stax::Relu]).unwrap();
    assert_eq!(network.name, "serial");

    let optimizer = docs::optimizers::momentum(1e-3, 0.9).unwrap();
    let state = optimizer.init_fn(&[vec![1.0, 2.0]]);
    let next = optimizer.update_fn(0, &[vec![0.5, -0.5]], &state).unwrap();
    assert_eq!(optimizer.name(), "momentum");
    assert_eq!(next.packed_state[0].params.len(), 2);
}

#[test]
fn jax_example_libraries_preserves_layer_validation() {
    assert!(docs::stax::dropout(0.5, "train").is_ok());
    assert!(docs::stax::dropout(0.5, "invalid").is_ok());
    assert!(docs::optimizers::piecewise_constant(&[10], &[1.0]).is_err());
}
