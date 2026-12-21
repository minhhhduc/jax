//! Contract coverage for `jax/_src/lax/__init__.py`.

use jax::_src::lax::{
    has_lax_export, lax_namespace_contract, LAX_INTERNAL_EXPORTS, LAX_INTERNAL_MODULES,
};

#[test]
fn lax_namespace_preserves_source_modules_and_aliases() {
    let contract = lax_namespace_contract();
    assert_eq!(contract.modules, LAX_INTERNAL_MODULES);
    assert_eq!(contract.exports, LAX_INTERNAL_EXPORTS);
    assert!(contract.modules.contains(&"lax"));
    assert!(contract.modules.contains(&"control_flow"));
    assert!(has_lax_export("add"));
    assert!(has_lax_export("dot_general_p"));
    assert!(has_lax_export("scan"));
    assert!(has_lax_export("FftType"));
    assert!(LAX_INTERNAL_EXPORTS.split_ascii_whitespace().count() >= 300);
}
