//! Port checks for `jax/_src/pallas/triton/pallas_call_registration.py`.

use std::collections::BTreeMap;

use jax::_src::core::CoreIrError;
use jax::_src::pallas::triton::core::CompilerParams;
use jax::_src::pallas::triton::lowering::validate_lowering_args;
use jax::_src::pallas::triton::pallas_call_registration::{
    CUSTOM_CALL_TARGET_NAME, avals_to_layouts, build_pallas_call_descriptor, normalize_grid,
    normalize_grid_scalar, resolve_compiler_params, sanitize_name, validate_gpu_available,
    validate_triton_lowering_args,
};

fn source_error(error: CoreIrError) -> jax::_src::core::SourceError {
    match error {
        CoreIrError::Source(error) => error,
        other => panic!("expected a source error, got {other:?}"),
    }
}

#[test]
fn grids_lower_to_three_dimensions() {
    assert_eq!(CUSTOM_CALL_TARGET_NAME, "__gpu$xla.gpu.triton");
    assert_eq!(normalize_grid(&[]).unwrap(), (1, 1, 1));
    assert_eq!(normalize_grid(&[8]).unwrap(), (8, 1, 1));
    assert_eq!(normalize_grid(&[8, 4]).unwrap(), (8, 4, 1));
    assert_eq!(normalize_grid(&[8, 4, 2]).unwrap(), (8, 4, 2));
    assert!(
        source_error(normalize_grid(&[1, 2, 3, 4]).unwrap_err())
            .message()
            .contains("`grid` should have three or fewer dimensions.")
    );
    assert_eq!(avals_to_layouts(&[2, 2]), vec![vec![1, 0], vec![1, 0]]);
    assert_eq!(avals_to_layouts(&[0]), vec![Vec::<usize>::new()]);
}

#[test]
fn lowering_argument_checks_and_defaults() {
    assert!(validate_triton_lowering_args(0, 0, false).is_ok());
    assert!(
        source_error(validate_triton_lowering_args(1, 0, false).unwrap_err())
            .message()
            .contains("dynamic grid bounds not supported in the Triton backend")
    );
    assert!(
        source_error(validate_triton_lowering_args(0, 1, false).unwrap_err())
            .message()
            .contains("scalar prefetch not implemented in the Triton backend")
    );
    assert!(
        source_error(validate_triton_lowering_args(0, 0, true).unwrap_err())
            .message()
            .contains("mesh is not supported in the Triton backend")
    );
    assert!(validate_lowering_args(0, 0, 0).is_ok());
    assert!(
        source_error(validate_lowering_args(0, 0, 1).unwrap_err())
            .message()
            .contains("scratch memory not implemented in the Triton backend")
    );

    let defaults = resolve_compiler_params(None, "cuda");
    assert_eq!(defaults.num_warps, 4);
    assert_eq!(defaults.num_stages, 3);
    assert_eq!(resolve_compiler_params(None, "rocm").num_stages, 1);

    let params = CompilerParams {
        num_warps: Some(8),
        num_stages: Some(2),
    };
    let resolved = resolve_compiler_params(Some(&params), "cuda");
    assert_eq!(resolved.num_warps, 8);
    assert_eq!(resolved.num_stages, 2);

    let partial = CompilerParams {
        num_warps: None,
        num_stages: Some(5),
    };
    let resolved = resolve_compiler_params(Some(&partial), "rocm");
    assert_eq!(resolved.num_warps, 4);
    assert_eq!(resolved.num_stages, 5);
}

#[test]
fn call_descriptor_keeps_backend_contract_at_the_boundary() {
    let params = CompilerParams {
        num_warps: Some(8),
        num_stages: None,
    };
    let metadata = BTreeMap::from([(String::from("kind"), String::from("test"))]);
    let descriptor = build_pallas_call_descriptor(
        "kernel/name",
        &[8, 4],
        "rocm",
        Some(&params),
        &[2, 0],
        &[1],
        &[(0, 0)],
        true,
        Some(&metadata),
        0,
        0,
        false,
    )
    .unwrap();

    assert_eq!(descriptor.custom_call_target, CUSTOM_CALL_TARGET_NAME);
    assert_eq!(descriptor.name, "kernel_name");
    assert_eq!(descriptor.grid, (8, 4, 1));
    assert_eq!(descriptor.num_warps, 8);
    assert_eq!(descriptor.num_stages, 1);
    assert_eq!(descriptor.operand_layouts, vec![vec![1, 0], vec![]]);
    assert_eq!(descriptor.result_layouts, vec![vec![0]]);
    assert_eq!(descriptor.input_output_aliases, vec![(0, 0)]);
    assert_eq!(
        descriptor.serialized_metadata.as_deref(),
        Some(r#"{"kind":"test"}"#)
    );
    assert_eq!(normalize_grid_scalar(7), (7, 1, 1));
    assert_eq!(sanitize_name("a:b/c"), "a_b_c");
    assert!(validate_gpu_available(true).is_ok());
    assert!(
        source_error(validate_gpu_available(false).unwrap_err())
            .message()
            .contains("No supported GPU devices found")
    );
}
