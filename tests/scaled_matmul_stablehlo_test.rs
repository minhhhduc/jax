//! Port of `jax/tests/scaled_matmul_stablehlo_test.py`.

use jax::_src::cudnn::scaled_matmul_stablehlo::ScaledMatmulConfig;

#[test]
fn scaled_matmul_config_with_dtype() {
    let cfg = ScaledMatmulConfig::with_dtype("f8_e4m3fn");
    assert_eq!(cfg.preferred_element_type.as_deref(), Some("f8_e4m3fn"));
}
