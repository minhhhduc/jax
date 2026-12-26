use jax::_src::core::CoreIrError;
use jax::_src::dtypes::DType;
use jax::{dlpack, flatten_util, random};
use jax::r#ref as ref_api;

#[test]
fn random_facade_matches_the_source_export_inventory() {
    assert!(random::has_random_export("PRNGKey"));
    assert!(random::has_random_export("multivariate_normal"));
    assert!(random::has_random_export("weibull_min"));
    assert!(random::has_random_export("uniform"));
    let _ = random::uniform::<jax::Array>;
    assert!(matches!(
        random::native_boundary("PRNGKey"),
        CoreIrError::UnsupportedProvider { operation: "PRNGKey" }
    ));
}

#[test]
fn ref_facade_exposes_source_names_and_aval_type() {
    assert!(ref_api::has_ref_export("AbstractRef"));
    assert!(ref_api::has_ref_export("addupdate"));
    assert!(ref_api::has_ref_export("new_ref"));
    let _: Option<ref_api::AbstractRef> = None;
    assert!(matches!(
        ref_api::native_boundary("get"),
        CoreIrError::UnsupportedProvider { operation: "get" }
    ));
}

#[test]
fn flatten_and_dlpack_facades_keep_explicit_boundaries() {
    assert!(flatten_util::has_flatten_util_export("ravel_rusttree"));
    assert!(dlpack::has_dlpack_export("from_dlpack"));
    assert!(dlpack::has_dlpack_export("is_supported_dtype"));
    assert!(dlpack::is_supported_dtype(DType::Float32));
    assert!(matches!(
        flatten_util::native_boundary("ravel_rusttree"),
        CoreIrError::UnsupportedProvider {
            operation: "ravel_rusttree"
        }
    ));
}
