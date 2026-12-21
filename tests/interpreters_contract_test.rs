use jax::_src::compiler::CompilerOptionsContract;
use jax::interpreters::{ad, batching, mlir, partial_eval, pxla};

#[test]
fn public_interpreter_facades_preserve_source_exports() {
    assert!(ad::has_ad_export("JVPTrace"));
    assert!(ad::has_ad_export("add_jaxvals_p"));
    assert!(batching::has_batching_export("broadcast"));
    assert_eq!(batching::zero_if_mapped, batching::ZeroIfMapped);
    assert!(mlir::has_mlir_export("lower_jaxpr_to_module"));
    assert!(partial_eval::has_partial_eval_export("dce_jaxpr_call_rule"));
    assert!(pxla::has_pxla_export("create_compile_options"));
}

#[test]
fn pxla_contracts_validate_before_native_handoff() {
    let base = CompilerOptionsContract::new(1, 2).unwrap();
    let options = pxla::create_compile_options(2, true, &[false], &[true], base).unwrap();
    assert!(options.parameter_is_tupled_arguments);
    assert_eq!(
        options.allow_spmd_sharding_propagation_to_output,
        vec![true]
    );

    let bad = CompilerOptionsContract::new(1, 1).unwrap();
    assert!(pxla::create_compile_options(2, false, &[], &[], bad).is_err());
    assert!(pxla::MeshComputation::new("", "module @x {}").is_err());
}

#[test]
fn pxla_deprecations_keep_source_names_and_messages() {
    let mut lookup = pxla::deprecation_lookup();
    assert!(!lookup.is_accelerated("MeshComputation").unwrap());
    let value = lookup.get("MeshComputation").unwrap();
    assert_eq!(*value, "MeshComputation");
    assert!(lookup.get("missing").is_err());
}
