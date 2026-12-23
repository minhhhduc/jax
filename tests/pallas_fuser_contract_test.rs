use jax::_src::core::{CoreIrError, SourceErrorClass};
use jax::_src::dtypes::DType;
use jax::_src::pallas::core::{BlockDim, BlockSpec};
use jax::_src::pallas::fuser::{
    block_spec::{
        BlockIndexSelector, block_specs_equal, init_block_transforms, make_scalar_prefetch_handler,
        validate_block_spec_arity, validate_scalar_prefetch_count, validate_scalar_prefetch_grid,
    },
    custom_fusion_lib::{
        CustomFusionContract, validate_custom_fusion_effects, validate_custom_fusion_outputs,
        validate_custom_fusion_rules,
    },
    fuser_utils::validate_fusion_values,
    fusible::{fusible_boundary, validate_fusible_batch_size, validate_fusible_metadata},
    fusible_dtype::validate_component_count,
    fusion::{Fusion, TensorType},
    jaxpr_fusion::{
        construct_output_permutation, validate_fusible_count, validate_output_fusion_disjointness,
        validate_output_fusion_groups,
    },
    shard_map_fusion::{validate_shard_block_containment, validate_shard_map_contract},
};

fn source_class(error: CoreIrError) -> SourceErrorClass {
    match error {
        CoreIrError::Source(error) => error.class(),
        other => panic!("expected source error, got {other:?}"),
    }
}

#[test]
fn block_spec_contracts_preserve_defaults_and_prefetch_validation() {
    let handler = make_scalar_prefetch_handler(&[1]);
    assert_eq!(handler.select(&[3, 7]).unwrap(), 7);
    assert!(handler.select::<usize>(&[]).is_err());
    assert!(validate_block_spec_arity(2, 2).is_ok());
    assert_eq!(
        source_class(validate_block_spec_arity(2, 1).unwrap_err()),
        SourceErrorClass::ValueError
    );
    assert!(validate_scalar_prefetch_grid(Some(2), true, "pull_block_spec").is_ok());
    assert_eq!(
        source_class(validate_scalar_prefetch_grid(None, true, "pull_block_spec").unwrap_err()),
        SourceErrorClass::ValueError
    );
    assert!(validate_scalar_prefetch_count(1, 1, "f").is_ok());

    let spec = BlockSpec::new(vec![BlockDim::Blocked(4)], None);
    let transforms = init_block_transforms(&[Some(spec.clone()), Some(spec.clone())]);
    assert!(matches!(
        transforms[1].as_ref().unwrap().block_index_transform,
        BlockIndexSelector::Arg(0)
    ));
    assert!(block_specs_equal(Some(&spec), Some(&spec), true));
}

#[test]
fn custom_fusion_and_fusion_metadata_are_checked_at_the_boundary() {
    assert!(validate_custom_fusion_rules("f", true, true).is_ok());
    assert!(validate_custom_fusion_rules("f", false, true).is_err());
    assert!(
        CustomFusionContract {
            func_name: "f".to_owned(),
            has_eval_rule: true,
            has_pull_block_spec_rule: true,
            has_push_block_spec_rule: true,
        }
        .validate()
        .is_ok()
    );
    assert!(
        CustomFusionContract {
            func_name: "f".to_owned(),
            has_eval_rule: true,
            has_pull_block_spec_rule: true,
            has_push_block_spec_rule: false,
        }
        .validate()
        .is_err()
    );

    assert!(validate_custom_fusion_effects("f", &[], None).is_ok());
    assert!(validate_custom_fusion_effects("f", &["io".to_owned()], None).is_err());
    let shape = [4usize];
    assert!(
        validate_custom_fusion_outputs("f", &[(&shape, "f32")], Some(&[(&shape, "f32")])).is_ok()
    );
    assert!(
        validate_custom_fusion_outputs("f", &[(&shape, "f32")], Some(&[(&shape, "f64")])).is_err()
    );

    let fusion = Fusion::with_defaults(
        |x: Vec<f32>| Ok(x.into_iter().map(|v| v + 1.0).collect::<Vec<_>>()),
        vec![TensorType::new(vec![2], DType::Float32)],
        vec![TensorType::new(vec![2], DType::Float32)],
    );
    assert!(fusion.strict_mode());
    assert_eq!(fusion.call(vec![1.0, 2.0]).unwrap(), vec![2.0, 3.0]);
}

#[test]
fn fuser_contracts_reject_unsupported_graphs_and_preserve_errors() {
    assert!(validate_fusible_batch_size(1).is_ok());
    assert!(validate_fusible_batch_size(2).is_err());
    assert!(validate_fusible_metadata(1, 2).is_ok());
    assert!(validate_fusible_metadata(3, 2).is_err());
    assert!(matches!(
        fusible_boundary(),
        CoreIrError::UnsupportedProvider { .. }
    ));

    assert!(validate_component_count("pack", "pair_f32", 2, 2).is_ok());
    assert_eq!(
        source_class(validate_component_count("pack", "pair_f32", 2, 1).unwrap_err()),
        SourceErrorClass::ValueError
    );
    assert!(validate_fusion_values(false, &[], false).is_ok());
    assert!(validate_fusion_values(true, &[], false).is_err());
    assert!(validate_fusion_values(false, &["dynamic_update_slice"], false).is_err());

    assert!(validate_fusible_count(1).is_ok());
    assert!(validate_fusible_count(0).is_err());
    assert!(validate_fusible_count(2).is_err());
    assert!(validate_output_fusion_disjointness(&[vec![true, false], vec![false, true]]).is_ok());
    assert!(validate_output_fusion_disjointness(&[vec![true], vec![true]]).is_err());
    assert!(validate_output_fusion_groups(1, true).is_ok());
    assert!(validate_output_fusion_groups(2, true).is_err());
    assert_eq!(
        construct_output_permutation(&[vec![true, false], vec![false, true]]).unwrap(),
        vec![0, 1]
    );

    assert!(validate_shard_block_containment(&[8, 8], &[4, 4], &[4, 2]).is_ok());
    assert!(validate_shard_block_containment(&[8, 8], &[4, 4], &[4, 8]).is_err());
    assert!(validate_shard_map_contract(true, true, false, false, false).is_ok());
    assert!(validate_shard_map_contract(false, true, false, false, false).is_err());
    assert!(validate_shard_map_contract(true, true, false, false, true).is_err());
}
