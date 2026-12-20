use jax::_src::pallas::mosaic_gpu::primitives::{
    set_max_registers_checks, wait_smem_to_gmem_checks,
};

#[test]
fn mosaic_gpu_control_arguments_match_source_contracts() {
    assert!(wait_smem_to_gmem_checks(0).is_ok());
    assert!(wait_smem_to_gmem_checks(-1).is_err());

    assert!(set_max_registers_checks(8, "increase").is_ok());
    assert!(set_max_registers_checks(16, "decrease").is_ok());
    assert!(set_max_registers_checks(0, "increase").is_err());
    assert!(set_max_registers_checks(10, "increase").is_err());
    assert!(set_max_registers_checks(8, "invalid").is_err());
}
