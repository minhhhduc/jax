use jax::_src::core::{CoreIrError, SourceError};
use jax::_src::layout::LayoutMode;
use jax::_src::pallas::mosaic_gpu::{
    helpers::{dynamic_scheduling_loop_boundary, nd_loop_schedule},
    lowering::{LoweringSemantics, ResourceEstimatorContext, Resources, WARPGROUP_SIZE},
    pipeline::validate_emit_pipeline,
    primitives::{WARP_SIZE, check_layout_mode},
};

fn source_error(error: CoreIrError) -> SourceError {
    match error {
        CoreIrError::Source(error) => error,
        other => panic!("expected source error, got {other:?}"),
    }
}

#[test]
fn mosaic_gpu_directory_contracts_align_resources_and_validate_pipeline() {
    assert_eq!(WARP_SIZE, 32);
    assert_eq!(WARPGROUP_SIZE, 128);

    let lane = ResourceEstimatorContext {
        reduction_scratch_bytes: 0,
        lowering_semantics: LoweringSemantics::Lane,
    };
    assert_eq!(lane.arrival_multiplier(), WARPGROUP_SIZE);
    let first = Resources::new(1, 1, 9).unwrap();
    assert_eq!(
        (
            first.smem_scratch_bytes,
            first.tmem_scratch_cols,
            first.tmem_collective_scratch_cols
        ),
        (1024, 8, 16)
    );
    let second = Resources::new(1024, 8, 8).unwrap();
    let combined = first.add(&second).unwrap();
    assert_eq!(
        (
            combined.smem_scratch_bytes,
            combined.tmem_scratch_cols,
            combined.tmem_collective_scratch_cols
        ),
        (2048, 16, 24)
    );

    assert!(validate_emit_pipeline(&[Some(2), None], 3, &[1], false).is_ok());
    assert!(
        source_error(validate_emit_pipeline(&[Some(0)], 1, &[0], false).unwrap_err())
            .message
            .contains("strictly positive")
    );
    assert!(
        source_error(validate_emit_pipeline(&[Some(2)], 1, &[1], false).unwrap_err())
            .message
            .contains("max_concurrent_steps")
    );
    assert!(matches!(
        validate_emit_pipeline(&[Some(2)], 2, &[], true),
        Err(CoreIrError::NotImplemented { .. })
            | Err(CoreIrError::UnsupportedProvider { .. })
            | Err(CoreIrError::Source(_))
    ));
}

#[test]
fn mosaic_gpu_directory_helpers_keep_native_boundaries() {
    let schedule = nd_loop_schedule(&[4, 2], None, 1, 2).unwrap();
    assert_eq!(schedule.len(), 4);
    assert_eq!(schedule[0].index, vec![0, 1]);
    assert!(matches!(
        dynamic_scheduling_loop_boundary(),
        CoreIrError::UnsupportedProvider { .. }
    ));
    assert!(check_layout_mode(LayoutMode::Auto).is_ok());
}
