use jax::docs::notebooks_remaining as docs;
use jax::_src::dtypes::DType;

#[test]
fn remaining_notebook_inventory_and_platform_contracts_match_source() {
    assert_eq!(docs::NOTEBOOKS.len(), 14);
    assert_eq!(docs::PALLAS_NOTEBOOKS.len(), 9);
    assert_eq!(docs::TEST_NOTEBOOK_PLATFORMS, &[("colab_cpu.ipynb", "cpu"), ("colab_gpu.ipynb", "gpu")]);
    assert_eq!(docs::LORENTZ_STATE_SHAPE, [3]);
    assert_eq!(docs::LORENTZ_STEP_COUNT, 40_000);
    assert_eq!(docs::WAVE_GRID_SHAPE, [8192, 1024]);
}

#[test]
fn remaining_notebooks_reuse_dtype_ode_and_collective_boundaries() {
    let contract = docs::notebook_contract();
    assert!(contract.lorentz_ode && contract.wave_halo_exchange);
    assert!(contract.jep_type_promotion && contract.pallas_descriptors && contract.platform_fixtures);
    assert_eq!(docs::jep::promoted_dtype(DType::Int32, DType::Float32).unwrap(), DType::Float32);
    assert!(docs::OdeOptions::default().validate().is_ok());
    assert!(docs::validate_time_grid(&[0.0, docs::LORENTZ_STEP_SIZE, 0.008]).is_ok());
    assert!(docs::validate_time_grid(&[0.0, 0.0]).is_err());
    let solution = docs::odeint_rk4(|y, _| vec![y[0]], &[1.0], &[0.0, 0.01]);
    assert_eq!(solution.len(), 2);
}

#[test]
fn pallas_and_wave_notebooks_keep_native_provider_boundaries() {
    assert_eq!(docs::PALLAS_NATIVE_BOUNDARIES.len(), 9);
    assert!(docs::PALLAS_NATIVE_BOUNDARIES.contains(&"pallas_call"));
    assert!(docs::PALLAS_NATIVE_BOUNDARIES.contains(&"tpu.make_async_remote_copy"));
    assert!(docs::pallas::docs_contract().tpu_pipeline_boundary);
    assert!(docs::wave_ppermute_contract("x", 4).is_ok());
    assert!(docs::validate_ppermute_pairs(&[(0, 1), (0, 2)]).is_err());
}
