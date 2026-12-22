//! Port checks for `CompilerParams` in `jax/_src/pallas/mosaic/core.py`
//! and `OptLevel` in `jax/_src/tpu_custom_call.py`.

use jax::_src::pallas::mosaic::core::{
    CompilerParams, CompilerParamsOverride, FlagValue, GridDimensionSemantics, HasSideEffects,
    Nullable, SideEffectType,
};
use jax::_src::tpu_custom_call::OptLevel;

#[test]
fn compiler_param_defaults_match_the_source() {
    let params = CompilerParams::default();
    assert_eq!(params.dimension_semantics, None);
    assert_eq!(params.has_side_effects, HasSideEffects::Bool(false));
    assert_eq!(params.serialization_format, 1);
    assert!(!params.disable_bounds_checks);
    assert!(!params.disable_semaphore_checks);
    assert!(!params.skip_device_barrier);
    assert!(!params.allow_collective_id_without_custom_barrier);
    assert!(params.shape_invariant_numerics);
    assert_eq!(params.use_tc_tiling_on_sc, None);
    assert!(params.needs_layout_passes);
    assert!(!params.fuse_transposed_lhs_in_matmul);
    assert_eq!(params.opt_level, None);
    assert_eq!(SideEffectType::Pure.as_str(), "pure");
    assert_eq!(
        SideEffectType::DATAFLOW_SIDE_EFFECTING.as_str(),
        "dataflow_side_effecting"
    );
    assert_eq!(SideEffectType::SIDE_EFFECTING.as_str(), "side_effecting");
}

#[test]
fn replace_applies_explicit_overrides() {
    let params = CompilerParams::default().replace(CompilerParamsOverride {
        dimension_semantics: Some(Some(vec![GridDimensionSemantics::Parallel])),
        has_side_effects: Some(HasSideEffects::SideEffectType(SideEffectType::SideEffecting)),
        flags: Some(Some(
            [("xla_tpu_foo".to_owned(), FlagValue::Int(3))]
                .into_iter()
                .collect(),
        )),
        vmem_limit_bytes: Some(Some(1024)),
        disable_bounds_checks: Some(true),
        use_tc_tiling_on_sc: Some(Nullable { inner: Some(true) }),
        opt_level: Some(Nullable {
            inner: Some(OptLevel::O3),
        }),
        ..Default::default()
    });
    assert_eq!(
        params.dimension_semantics,
        Some(vec![GridDimensionSemantics::Parallel])
    );
    assert_eq!(
        params.has_side_effects,
        HasSideEffects::SideEffectType(SideEffectType::SideEffecting)
    );
    assert_eq!(params.vmem_limit_bytes, Some(1024));
    assert!(params.disable_bounds_checks);
    assert_eq!(params.use_tc_tiling_on_sc, Some(true));
    assert_eq!(params.opt_level, Some(OptLevel::O3));
    assert_eq!(params.serialization_format, 1);
    assert!(params.shape_invariant_numerics);

    // An explicit `None` clears a field again.
    let cleared = params.replace(CompilerParamsOverride {
        vmem_limit_bytes: Some(None),
        ..Default::default()
    });
    assert_eq!(cleared.vmem_limit_bytes, None);
}

#[test]
fn opt_level_values_match_the_source_enum() {
    let levels = [OptLevel::O0, OptLevel::O1, OptLevel::O2, OptLevel::O3];
    let names: Vec<&str> = levels.iter().map(|level| level.as_str()).collect();
    assert_eq!(names, vec!["O0", "O1", "O2", "O3"]);
    assert_eq!(OptLevel::O2.to_string(), "O2");
}
