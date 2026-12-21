use jax::{_src::core::CoreIrError, lax};

#[test]
fn public_lax_facade_preserves_internal_and_direct_exports() {
    assert!(lax::has_lax_public_export("add"));
    assert!(lax::has_lax_public_export("linalg"));
    assert!(lax::has_lax_public_export("psend"));
    assert!(lax::has_lax_public_export("precv"));
}

#[test]
fn public_lax_linalg_facade_preserves_source_inventory() {
    assert!(lax::linalg::has_linalg_export("cholesky"));
    assert!(lax::linalg::has_linalg_export("hessenberg"));
    assert!(lax::linalg::has_linalg_export("tridiagonal_solve_p"));
}

#[test]
fn deprecated_and_native_lax_paths_are_explicit_boundaries() {
    assert!(matches!(
        lax::native_boundary("psend"),
        CoreIrError::UnsupportedProvider { operation: "psend" }
    ));
    assert!(matches!(
        lax::linalg::native_boundary("hessenberg"),
        CoreIrError::UnsupportedProvider {
            operation: "hessenberg"
        }
    ));
}
