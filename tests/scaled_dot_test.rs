//! Port of `jax/tests/scaled_dot_test.py`.

use jax::_src::cudnn::scaled_matmul_stablehlo::ScaledMatmulConfig;

#[test]
fn scaled_dot_config_stores_dtype() {
    let cfg = ScaledMatmulConfig::with_dtype("f8_e5m2");
    assert_eq!(cfg.preferred_element_type.as_deref(), Some("f8_e5m2"));
}
