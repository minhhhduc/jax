//! Port of `jax/tests/cudnn_fusion_test.py`.

use jax::_src::cudnn::fusion::FusionOptions;

#[test]
fn fusion_options_default_and_new() {
    assert!(!FusionOptions::default().allow_reorder);
    assert!(FusionOptions::new(true).allow_reorder);
}
