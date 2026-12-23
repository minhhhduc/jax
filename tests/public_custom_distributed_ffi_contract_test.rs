use jax::_src::core::CoreIrError;
use jax::{custom_batching, custom_derivatives, distributed, ffi};

#[test]
fn custom_batching_and_derivatives_match_source_export_inventories() {
    assert!(custom_batching::has_custom_batching_export("custom_vmap"));
    assert!(custom_batching::has_custom_batching_export("sequential_vmap"));
    assert!(custom_derivatives::has_custom_derivatives_export("custom_gradient"));
    assert!(custom_derivatives::has_custom_derivatives_export("CustomVJPPrimal"));
    assert!(custom_derivatives::has_custom_derivatives_export("SymbolicZero"));
    let _: Option<custom_derivatives::SymbolicZero> = None;
    assert!(matches!(
        custom_batching::native_boundary("custom_vmap"),
        CoreIrError::UnsupportedProvider {
            operation: "custom_vmap"
        }
    ));
}

#[test]
fn distributed_and_ffi_facades_match_source_names() {
    assert!(distributed::has_distributed_export("initialize"));
    assert!(distributed::has_distributed_export("shutdown"));
    assert!(!distributed::is_initialized());
    assert!(ffi::has_ffi_export("register_ffi_target"));
    assert!(ffi::has_ffi_export("abstract_token"));
    let _ = ffi::abstract_token;
}

#[test]
fn unsupported_custom_derivative_and_ffi_names_remain_explicit() {
    assert!(matches!(
        custom_derivatives::native_boundary("closure_convert"),
        CoreIrError::UnsupportedProvider {
            operation: "closure_convert"
        }
    ));
    assert!(matches!(
        ffi::native_boundary("ffi_call"),
        CoreIrError::UnsupportedProvider { operation: "ffi_call" }
    ));
}
