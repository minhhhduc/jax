use jax::{_src::core::CoreIrError, scipy};

#[test]
fn public_scipy_facade_preserves_lazy_module_names() {
    assert!(scipy::has_scipy_export("linalg"));
    assert!(scipy::has_scipy_export("interpolate"));
    assert!(scipy::has_scipy_export("special"));
}

#[test]
fn public_scipy_submodules_preserve_source_inventories() {
    assert!(scipy::linalg::has_linalg_export("hessenberg"));
    assert!(scipy::special::has_special_export("bessel_jn"));
    assert!(scipy::interpolate::has_interpolate_export(
        "RegularGridInterpolator"
    ));
    assert!(scipy::optimize::has_optimize_export("minimize"));
}

#[test]
fn unsupported_scipy_names_stay_explicit_native_boundaries() {
    assert!(matches!(
        scipy::special::native_boundary("bessel_jn"),
        CoreIrError::UnsupportedProvider {
            operation: "bessel_jn"
        }
    ));
    assert!(matches!(
        scipy::interpolate::native_boundary("RegularGridInterpolator"),
        CoreIrError::UnsupportedProvider {
            operation: "RegularGridInterpolator"
        }
    ));
}
