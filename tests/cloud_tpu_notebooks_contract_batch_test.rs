use jax::docs::cloud_tpu_colabs_JAX_NeurIPS_2020_demo as neurips;
use jax::docs::cloud_tpu_colabs_JAX_demo as demo;
use jax::docs::cloud_tpu_colabs_Pmap_Cookbook as cookbook;

#[test]
fn jax_demo_contract_covers_frontend_transform_pipeline() {
    let contract = demo::notebook_contract();
    assert!(contract.random_keys && contract.autodiff && contract.staging && contract.batching);
    assert!(contract.jaxpr && contract.pmap && contract.collectives && contract.static_arguments);
    assert_eq!(demo::KEY_SHAPE, [2]);
    assert_eq!(demo::pmap_contract("i", 4).unwrap().global_axis_size, 4);
    assert_eq!(demo::AxisName::named("i").to_string(), "i");
}

#[test]
fn neurips_contract_keeps_sharded_jit_at_native_boundary() {
    let contract = neurips::notebook_contract();
    assert!(contract.autodiff && contract.staging && contract.pmap && contract.collectives);
    assert!(contract.convolution && contract.sharded_jit_boundary);
    assert_eq!(
        neurips::sharded_jit_boundary().to_string(),
        "core IR provider operation sharded_jit native lowering is not implemented"
    );
}

#[test]
fn pmap_cookbook_collectives_validate_frontend_descriptors() {
    let contract = cookbook::notebook_contract();
    assert!(contract.pmap && contract.nested_pmap && contract.psum && contract.ppermute);
    assert!(contract.jaxpr && contract.autodiff);
    assert_eq!(cookbook::nested_axis_names(), ["rows", "cols"]);
    let psum = cookbook::psum_contract("i", 4).unwrap();
    assert_eq!(psum.kind, cookbook::NotebookCollective::Psum);
    assert!(cookbook::ppermute_contract("i", 4, &[(0, 1), (1, 0)]).is_ok());
    assert!(cookbook::ppermute_contract("i", 4, &[(0, 4)]).is_err());
    assert!(cookbook::validate_ppermute_pairs(&[(0, 1), (0, 2)]).is_err());
}

#[test]
fn pmap_defaults_preserve_source_axis_contract() {
    let options = cookbook::PmapOptions::default();
    assert_eq!(options.in_axes, Some(0));
    assert_eq!(options.out_axes, Some(0));
    assert!(options.validate_axes(&[1], &[1]).is_ok());
    assert_eq!(cookbook::AxisName::named("rows").to_string(), "rows");
}
