use jax::_src::compiler::{
    CompileOptions, CompilerEffortLevel, CompilerOptionsContract, add_disabled_hlo_pass, compile_jaxpr,
    validate_device_assignment_shape, validate_stablehlo_text,
};
use jax::_src::core::{
    AbstractValueRef, Atom, CoreIrValue, Jaxpr, JaxprConstructionRuntime, JaxprEqnContext,
    JaxprEqnContextProvider, JaxprParams, ShapedArray, SourceError, Var, new_jaxpr_eqn,
    primitive, primitive_ref,
};
use jax::_src::dtypes::DType;
use jax::_src::effects::Effects;
use jax::_src::source_info_util::new_source_info;
use jax::_src::stages::Wrapped;
use jax::_src::xla_bridge::{PJRT_PLUGIN_PATH_ENV, PjrtBackend, default_backend_plugin_path};
use num_bigint::BigInt;

struct Ctx;
impl JaxprEqnContextProvider for Ctx {
    fn current_xla_metadata(&self) -> Result<Option<Vec<(String, CoreIrValue)>>, SourceError> {
        Ok(None)
    }
    fn jaxpr_eqn_ctx_values(&self) -> Result<Vec<CoreIrValue>, SourceError> {
        Ok(Vec::new())
    }
}
impl JaxprConstructionRuntime for Ctx {
    fn enable_checks(&self) -> bool {
        false
    }
}

fn build_add_jaxpr() -> Jaxpr {
    let aval = AbstractValueRef::new(ShapedArray::new(vec![BigInt::from(4)], DType::Float32, false));
    let x = Var::new(aval.clone());
    let y = Var::new(aval.clone());
    let out = Var::new(aval);
    let eqn = new_jaxpr_eqn(
        vec![Atom::Var(x.clone()), Atom::Var(y.clone())],
        vec![out.clone()],
        primitive_ref(&primitive("add")),
        JaxprParams::default(),
        Effects::new(),
        Some(new_source_info()),
        JaxprEqnContext::new(&Ctx).unwrap(),
    );
    Jaxpr::new_normal(
        &Ctx,
        vec![],
        vec![x, y],
        vec![Atom::Var(out)],
        vec![eqn],
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap()
}

#[test]
fn optional_live_plugin_compiles_add_jaxpr() {
    if std::env::var_os(PJRT_PLUGIN_PATH_ENV).is_none() {
        return;
    }
    let path = default_backend_plugin_path().expect("non-empty plugin path");
    let backend = unsafe { PjrtBackend::load(path) }.expect("load PJRT plugin");
    let jaxpr = build_add_jaxpr();
    let loaded = compile_jaxpr(&backend.client, "add_fn", &jaxpr, &[]).expect("compile add_fn");
    let executable = loaded.get_executable().expect("get executable");
    assert_eq!(executable.num_outputs().expect("num_outputs"), 1);
}

#[test]
fn default_compile_options_request_one_replica_and_partition() {
    let options = jax::_src::compiler::DEFAULT_COMPILE_OPTIONS;
    // CompileOptionsProto.executable_build_options = 3 (length-delimited).
    assert_eq!(options[0], 0x1A);
    let len = options[1] as usize;
    assert_eq!(len, options.len() - 2);
    let build_options = &options[2..];
    // ExecutableBuildOptionsProto.num_replicas = 4 and num_partitions = 5.
    assert_eq!(build_options, &[0x20, 0x01, 0x28, 0x01]);
}

#[test]
fn compiler_config_contracts_preserve_effort_values_and_disabled_passes() {
    assert_eq!(CompilerEffortLevel::from_name("UNKNOWN").unwrap().value(), 0);
    assert_eq!(CompilerEffortLevel::from_name("O2").unwrap().value(), 29);
    assert_eq!(CompilerEffortLevel::from_name("missing"), None);
    assert_eq!(
        add_disabled_hlo_pass(" cse, , algebraic-simplifier ", "fusion"),
        "cse,algebraic-simplifier,fusion"
    );
    assert_eq!(add_disabled_hlo_pass("cse,fusion", "fusion"), "cse,fusion");
}

#[test]
fn compiler_error_display_preserves_source_lowering_message() {
    let error = jax::_src::compiler::CompilerError::Lowering(
        jax::_src::core::CoreIrError::ValueError {
            message: "invalid StableHLO module".to_owned(),
        },
    );
    assert_eq!(
        error.to_string(),
        "compiler lowering error: invalid StableHLO module"
    );
}

#[test]
fn compiler_frontend_rejects_empty_stablehlo_before_pjrt() {
    let error = validate_stablehlo_text(" \n\t").unwrap_err();
    assert_eq!(
        error.to_string(),
        "compiler lowering error: StableHLO MLIR text must not be empty"
    );
    let empty_name_error = Wrapped::new("", build_add_jaxpr()).lower().unwrap_err();
    assert_eq!(
        empty_name_error.to_string(),
        "StableHLO module name must not be empty"
    );
}

#[test]
fn compiler_compile_options_contracts_encode_topology_and_reject_invalid_dimensions() {
    let options = CompileOptions::new(300, 129).unwrap();
    assert_eq!(options.num_replicas(), 300);
    assert_eq!(options.num_partitions(), 129);
    assert_eq!(
        options.serialize(),
        [0x1A, 0x06, 0x20, 0xAC, 0x02, 0x28, 0x81, 0x01]
    );

    for (replicas, partitions, message) in [
        (0, 1, "num_replicas and num_partitions must be positive"),
        (1, 0, "num_replicas and num_partitions must be positive"),
        (i32::MAX as usize + 1, 1, "num_replicas and num_partitions must fit in int32"),
    ] {
        let error = CompileOptions::new(replicas, partitions).unwrap_err();
        assert_eq!(error.to_string(), format!("compiler lowering error: {message}"));
    }
}

#[test]
fn compiler_device_assignment_contracts_normalize_and_validate_shape() {
    assert_eq!(
        validate_device_assignment_shape(4, 1, &[4]).unwrap(),
        [4, 1]
    );
    assert_eq!(
        validate_device_assignment_shape(4, 2, &[4, 2]).unwrap(),
        [4, 2]
    );
    for (replicas, partitions, shape, message) in [
        (
            3,
            1,
            &[4][..],
            "device_assignment does not match num_replicas: [4] vs 3",
        ),
        (
            4,
            2,
            &[4, 1][..],
            "device_assignment does not match num_partitions: [4, 1] vs 2",
        ),
        (
            4,
            1,
            &[4, 1, 1][..],
            "device_assignment must have rank 1 or 2, got shape [4, 1, 1]",
        ),
    ] {
        let error = validate_device_assignment_shape(replicas, partitions, shape).unwrap_err();
        assert_eq!(error.to_string(), format!("compiler lowering error: {message}"));
    }
}

#[test]
fn compiler_frontend_options_preserve_compile_metadata_contract() {
    let contract = CompilerOptionsContract::new(2, 1)
        .unwrap()
        .with_device_assignment(&[2], &[7, 9])
        .unwrap()
        .with_remat_opt_pass_policy("cse, rematerialization");
    assert_eq!(contract.topology.num_replicas(), 2);
    assert_eq!(contract.topology.num_partitions(), 1);
    assert_eq!(contract.device_assignment.as_ref().unwrap().shape(), [2, 1]);
    assert_eq!(contract.device_assignment.as_ref().unwrap().ids(), [7, 9]);
    assert_eq!(contract.optimization_level, CompilerEffortLevel::Unknown);
    assert_eq!(contract.memory_fitting_level, CompilerEffortLevel::O2);
    assert!(contract.detailed_logging);
    assert_eq!(contract.disabled_hlo_passes, "cse, rematerialization");

    let disabled = CompilerOptionsContract {
        remat_opt_pass_enabled: false,
        ..CompilerOptionsContract::new(1, 1).unwrap()
    }
    .with_remat_opt_pass_policy(" cse, ");
    assert_eq!(disabled.disabled_hlo_passes, "cse,rematerialization");
    assert_eq!(
        CompilerOptionsContract::resolve_profile_version(7, Some(9)),
        7
    );
    assert_eq!(
        CompilerOptionsContract::resolve_profile_version(0, Some(9)),
        9
    );
    assert_eq!(
        CompilerOptionsContract::resolve_profile_version(0, Some(0)),
        -1
    );

    let error = CompilerOptionsContract::new(2, 1)
        .unwrap()
        .with_device_assignment(&[2], &[7])
        .unwrap_err();
    assert!(error.to_string().contains("contains 1 device ids, expected 2"));
}
