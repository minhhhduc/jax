use jax::docs::notebooks::{
    cute_dsl_jax as cute, thinking_in_jax as thinking,
    Writing_custom_interpreters_in_Jax as interpreters,
};

#[test]
fn cute_dsl_notebook_preserves_frontend_launch_descriptors() {
    let contract = cute::notebook_contract();
    assert!(contract.launch_descriptors && contract.shape_dtype_contracts);
    assert!(contract.static_scalar_params && contract.random_key_stream);
    assert!(contract.native_cuda_boundary);
    let tensor = cute::CuteTensor::new(vec![1, 128, 4], cute::DType::Float32);
    let descriptor = cute::launch_vector_add(7, &tensor, &tensor, &tensor).unwrap();
    assert_eq!(descriptor.grid, [4, 1, 1]);
    assert_eq!(descriptor.block, [128, 1, 1]);
}

#[test]
fn thinking_notebook_preserves_transform_validation_contracts() {
    let contract = thinking::notebook_contract();
    assert!(contract.immutable_arrays && contract.jit_staging && contract.autodiff_composition);
    assert!(contract.random_key_discipline && contract.sharding_metadata && contract.debug_callbacks);
    assert_eq!(thinking::validate_vmap_axis_size(&[8, 8], None).unwrap(), 8);
    assert!(thinking::validate_vmap_axis_size(&[8, 4], None).is_err());
    thinking::validate_jacfwd_input(thinking::DType::Float32, false).unwrap();
}

#[test]
fn custom_interpreter_notebook_reuses_jaxpr_and_native_contracts() {
    let contract = interpreters::notebook_contract();
    assert!(contract.jaxpr_inspection && contract.forward_evaluation);
    assert!(contract.reverse_interpretation && contract.primitive_registry);
    assert!(contract.transform_composition && contract.native_lowering_boundary);
    let aval = interpreters::ShapedArray::new(Vec::<usize>::new(), interpreters::DType::Float32);
    let input = interpreters::Var::new(aval.clone());
    let mut builder = interpreters::JaxprBuilder::new();
    let [out] = builder
        .add_eqn(
            interpreters::ADD_P,
            vec![
                interpreters::Atom::Var(input.clone()),
                interpreters::Atom::Lit(interpreters::Lit::new("1.0", aval)),
            ],
            Default::default(),
        )
        .unwrap()
        .try_into()
        .unwrap();
    let jaxpr = builder
        .finish(vec![input], vec![interpreters::Atom::Var(out)])
        .unwrap();
    assert_eq!(interpreters::jit_contract(&jaxpr).unwrap().primitive, interpreters::XLA_CALL_P);
}
