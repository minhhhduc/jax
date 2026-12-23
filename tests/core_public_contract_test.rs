use jax::{_src::core::CoreIrError, api_util, avals, core, dtypes};

#[test]
fn public_core_facades_match_source_import_inventories() {
    assert!(core::has_core_export("eval_jaxpr"));
    assert!(api_util::has_api_util_export("flatten_fun_nokwargs"));
    assert!(avals::has_avals_export("AvalDType"));
    assert!(dtypes::has_dtypes_export("canonicalize_dtype"));
}

#[test]
fn public_avals_reexport_real_dtype_descriptors() {
    assert_eq!(avals::F32.dtype, jax::_src::dtypes::DType::Float32);
    assert_eq!(avals::I64.dtype, jax::_src::dtypes::DType::Int64);
    assert_eq!(avals::F32.shape(&[2, 3]).shape().len(), 2);
}

#[test]
fn unresolved_public_names_remain_explicit_boundaries() {
    assert!(matches!(
        dtypes::native_boundary("prng_key"),
        CoreIrError::UnsupportedProvider {
            operation: "prng_key"
        }
    ));
    assert!(matches!(
        core::native_boundary("pytype_aval_mappings"),
        CoreIrError::UnsupportedProvider {
            operation: "pytype_aval_mappings"
        }
    ));
}
