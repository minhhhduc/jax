use jax::_src::core::{AbstractValueRef, CoreIrError, ShapedArray, SourceErrorClass};
use jax::_src::dtypes::DType;
use jax::_src::pallas::fuser::{
    block_spec::{
        RuleKind, get_fusion_values, get_stateful_input_fusion_values,
        get_stateful_output_fusion_values, pull_block_spec, push_block_spec,
        push_pull_block_spec, register_eval_rule, register_pull_block_spec_rule,
        register_push_block_spec_rule, register_usage_rule,
    },
    custom_fusion_lib::custom_fusion,
    discharge_state,
    fusible::{DISABLE_NESTED_FUSE_CONFIG, FusibleMeta},
    fusible_dtype::{Context, FusibleElementDType, pack, unpack},
    jaxpr_fusion::{FuseOptions, construct_input_fusion, fuse_jaxpr},
    make_jaxpr,
    shard_map_fusion::fuse_shard_map_jaxpr,
};

fn source_class(error: CoreIrError) -> SourceErrorClass {
    match error {
        CoreIrError::Source(error) => error.class(),
        other => panic!("expected source error, got {other:?}"),
    }
}

#[test]
fn fuser_directory_exports_frontend_contracts() {
    assert_eq!(
        register_usage_rule("add"),
        jax::_src::pallas::fuser::block_spec::RuleRegistration {
            primitive: "add".to_owned(),
            kind: RuleKind::Usage,
        }
    );
    assert_eq!(register_eval_rule("add").kind, RuleKind::Eval);
    assert_eq!(
        register_pull_block_spec_rule("add").kind,
        RuleKind::PullBlockSpec
    );
    assert_eq!(
        register_push_block_spec_rule("add").kind,
        RuleKind::PushBlockSpec
    );

    let mut decorator = custom_fusion::new("f");
    assert!(decorator.validate().is_err());
    decorator.def_eval_rule();
    decorator.def_pull_block_spec();
    decorator.def_push_block_spec();
    decorator.def_pallas_impl();
    assert!(decorator.validate().is_ok());

    assert_eq!(
        DISABLE_NESTED_FUSE_CONFIG,
        "pallas_fuser_disable_nested_fuse"
    );
    let meta = FusibleMeta::new(1, 2, true);
    assert_eq!((meta.num_consts, meta.num_in_avals), (1, 2));
    assert!(FuseOptions::default().resolve_fusion_dtypes);
}

#[test]
fn fuser_dtype_contract_keeps_native_boundaries_explicit() {
    let dtype = FusibleElementDType::new("pair_f32", 2).unwrap();
    assert!(dtype.validate_pack(2).is_ok());
    assert_eq!(
        source_class(dtype.validate_unpack(1).unwrap_err()),
        SourceErrorClass::ValueError
    );
    assert!(Context::default().resolve_fusion_dtypes);

    let aval = AbstractValueRef::new(ShapedArray::new(
        vec![num_bigint::BigInt::from(1)],
        DType::Float32,
        false,
    ));
    assert_eq!(
        source_class(pack(&[aval.clone()], None, "float32").unwrap_err()),
        SourceErrorClass::ValueError
    );
    assert_eq!(
        source_class(unpack(&aval, None, "float32").unwrap_err()),
        SourceErrorClass::ValueError
    );
}

#[test]
fn fuser_tracing_and_native_entrypoints_do_not_emulate_execution() {
    for error in [
        pull_block_spec(),
        push_block_spec(),
        push_pull_block_spec(),
        get_fusion_values(),
        get_stateful_input_fusion_values(),
        get_stateful_output_fusion_values(),
        make_jaxpr(),
        discharge_state(),
        construct_input_fusion(),
        fuse_jaxpr(),
        fuse_shard_map_jaxpr(),
    ] {
        assert!(matches!(
            error,
            CoreIrError::UnsupportedProvider { .. } | CoreIrError::Source(_)
        ));
    }
}

#[test]
fn stateful_fuser_exports_are_unique_and_explicit() {
    for name in [
        "get_stateful_input_fusion_values",
        "get_stateful_output_fusion_values",
    ] {
        assert!(jax::pallas::fuser::has_fuser_export(name));
        assert_eq!(
            jax::pallas::fuser::FUSER_PUBLIC_EXPORTS
                .iter()
                .filter(|export| **export == name)
                .count(),
            1
        );
    }
}
