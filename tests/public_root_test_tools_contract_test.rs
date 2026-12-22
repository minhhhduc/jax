use jax::_src::core::CoreIrError;
use jax::{test_util, tools};

#[test]
fn root_facade_matches_baseline_public_names() {
    assert!(jax::has_jax_export("__version__"));
    assert!(jax::has_jax_export("jit"));
    assert!(jax::has_jax_export("custom_vjp"));
    assert!(jax::has_jax_export("numpy"));
    assert!(jax::has_jax_export("memory"));
    let _: Option<jax::Array> = None;
    assert!(matches!(
        jax::native_boundary("cloud_tpu_init"),
        CoreIrError::UnsupportedProvider {
            operation: "cloud_tpu_init"
        }
    ));
}

#[test]
fn test_util_facade_matches_source_exports() {
    assert!(test_util::has_test_util_export("check_grads"));
    assert!(test_util::has_test_util_export("check_jvp"));
    assert!(test_util::has_test_util_export("check_vjp"));
    assert!(matches!(
        test_util::native_boundary("check_grads"),
        CoreIrError::UnsupportedProvider {
            operation: "check_grads"
        }
    ));
}

#[test]
fn empty_package_initializers_remain_empty() {
    assert!(!tools::has_tools_export("evaluate_sampler_bias"));
    assert!(!jax::_src::has_src_export("core"));
}
