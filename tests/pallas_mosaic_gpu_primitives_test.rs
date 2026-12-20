//! Port checks for the Mosaic GPU primitive argument validation.

use jax::_src::core::{CoreIrError, SourceError};
use jax::_src::layout::LayoutMode;
use jax::_src::pallas::core::MemorySpace as PallasMemorySpace;
use jax::_src::pallas::mosaic_gpu::core::MemorySpace;
use jax::_src::pallas::mosaic_gpu::primitives::{
    check_barrier_ref, check_is_ref, check_layout_mode, check_ref, check_ref_from_pallas,
    wait_gmem_to_smem_checks,
};

fn source_error(error: CoreIrError) -> SourceError {
    match error {
        CoreIrError::Source(error) => error,
        other => panic!("expected a source error, got {other:?}"),
    }
}

#[test]
fn ref_memory_space_checks() {
    assert!(check_ref(None, MemorySpace::Gmem, "copy", "Ref{gmem}").is_ok());
    assert!(check_ref(Some(MemorySpace::Smem), MemorySpace::Smem, "copy", "Ref").is_ok());
    assert!(source_error(
        check_ref(Some(MemorySpace::Gmem), MemorySpace::Smem, "copy", "Ref{gmem}").unwrap_err()
    )
    .message()
    .contains("copy must be a SMEM reference, got Ref{gmem}"));
    assert!(source_error(
        check_ref(Some(MemorySpace::Regs), MemorySpace::Tmem, "tmem", "Ref{regs}").unwrap_err()
    )
    .message()
    .contains("must be a TMEM reference"));

    assert!(check_barrier_ref(Some(MemorySpace::Smem), "Barrier").is_ok());
    assert!(source_error(check_barrier_ref(None, "Barrier").unwrap_err())
        .message()
        .contains("barrier must be a SMEM reference"));

    assert!(source_error(check_is_ref(false, "copy", "4").unwrap_err())
        .message()
        .contains("copy must be a reference, got 4"));
    assert!(check_is_ref(true, "copy", "Ref").is_ok());

    // Default/None pallas spaces are treated as GMEM.
    assert!(check_ref_from_pallas(None, MemorySpace::Gmem, "copy", "Ref").is_ok());
    assert!(check_ref_from_pallas(
        Some(PallasMemorySpace::Default),
        MemorySpace::Gmem,
        "copy",
        "Ref"
    )
    .is_ok());
    assert!(check_ref_from_pallas(Some(PallasMemorySpace::Any), MemorySpace::Gmem, "copy", "Ref")
        .is_err());
}

#[test]
fn layout_mode_and_wait_checks() {
    assert!(check_layout_mode(LayoutMode::Auto).is_ok());
    assert!(check_layout_mode(LayoutMode::PallasGpu).is_ok());
    assert!(source_error(check_layout_mode(LayoutMode::Jax).unwrap_err())
        .message()
        .contains("Layout mode must be PALLAS_GPU or AUTO, when tracing a Pallas/Mosaic GPU kernel, but got LayoutMode.JAX"));
    assert!(source_error(check_layout_mode(LayoutMode::PallasTpu).unwrap_err())
        .message()
        .contains("LayoutMode.PALLAS_TPU"));

    assert!(wait_gmem_to_smem_checks(0).is_ok());
    assert!(wait_gmem_to_smem_checks(7).is_ok());
    assert!(source_error(wait_gmem_to_smem_checks(-1).unwrap_err())
        .message()
        .contains("n must be a non-negative integer, got -1"));
}

#[test]
fn copy_abstract_checks() {
    use jax::_src::dtypes::DType;
    use jax::_src::pallas::mosaic_gpu::primitives::{
        CopyOperand, GmemToSmemOptions, IM2COL_INDEXING_ERROR, copy_gmem_to_smem_checks,
        copy_smem_to_gmem_checks,
    };

    let operand = |space, dtype, shape: &[usize]| CopyOperand {
        memory_space: Some(space),
        dtype,
        shape: shape.to_vec(),
        aval_repr: "Ref".to_owned(),
    };
    let smem = operand(MemorySpace::Smem, DType::Float32, &[4, 8]);
    let gmem = operand(MemorySpace::Gmem, DType::Float32, &[4, 8]);

    assert!(copy_smem_to_gmem_checks(&smem, &gmem).is_ok());
    assert!(source_error(
        copy_smem_to_gmem_checks(&gmem, &gmem).unwrap_err()
    )
    .message()
    .contains("src must be a SMEM reference"));
    assert!(source_error(copy_smem_to_gmem_checks(
        &smem,
        &operand(MemorySpace::Gmem, DType::Float32, &[4, 9])
    )
    .unwrap_err())
    .message()
    .contains("Expected shapes to match, but src has shape (4, 8) and dst has shape (4, 9)"));
    assert!(source_error(copy_smem_to_gmem_checks(
        &smem,
        &operand(MemorySpace::Gmem, DType::Float64, &[4, 8])
    )
    .unwrap_err())
    .message()
    .contains("Expected dtypes to match but src had type float32 and dst had type float64"));

    assert!(copy_gmem_to_smem_checks(&gmem, &smem, &GmemToSmemOptions::default()).is_ok());
    let mut options = GmemToSmemOptions::default();
    options.barrier = Some(operand(MemorySpace::Gmem, DType::Int32, &[]));
    assert!(source_error(
        copy_gmem_to_smem_checks(&gmem, &smem, &options).unwrap_err()
    )
    .message()
    .contains("barrier must be a SMEM reference"));

    let mut im2col = GmemToSmemOptions::default();
    im2col.first_transform_is_im2col = true;
    im2col.src_ndim = 2;
    assert!(copy_gmem_to_smem_checks(&gmem, &smem, &im2col).is_ok());
    im2col.non_indexer_names = vec!["transpose".to_owned()];
    assert!(source_error(copy_gmem_to_smem_checks(&gmem, &smem, &im2col).unwrap_err())
        .message()
        .contains("Only indexing is supported on im2col-transformed refs, got [transpose]"));
    let mut bad_rank = GmemToSmemOptions::default();
    bad_rank.first_transform_is_im2col = true;
    bad_rank.src_ndim = 3;
    assert!(source_error(copy_gmem_to_smem_checks(&gmem, &smem, &bad_rank).unwrap_err())
        .message()
        .contains(IM2COL_INDEXING_ERROR));

    // A partitioned copy expects `axis_size` times the partitioned dst dim.
    let partitioned_dst = operand(MemorySpace::Smem, DType::Float32, &[4, 8]);
    let partitioned_src = operand(MemorySpace::Gmem, DType::Float32, &[4, 16]);
    let mut partitioned = GmemToSmemOptions::default();
    partitioned.partition_axis = Some(1);
    partitioned.axis_size = 2;
    assert!(copy_gmem_to_smem_checks(&partitioned_src, &partitioned_dst, &partitioned).is_ok());
    assert!(source_error(copy_gmem_to_smem_checks(&gmem, &partitioned_dst, &partitioned).unwrap_err())
        .message()
        .contains("Dim 1 is partitioned over an axis of size 2."));
}

#[test]
fn copy_barrier_and_debug_effects() {
    use jax::_src::debugging::{
        DebugEffect, OrderedDebugEffect, debug_effect, registered_debug_effect_sets,
    };
    use jax::_src::pallas::mosaic_gpu::core::memory_effect;
    use jax::_src::pallas::mosaic_gpu::primitives::{
        barrier_effects, barrier_test_abstract_value, copy_effects, print_layout_effects,
    };
    use jax::_src::state::types::{ReadEffect, WriteEffect};

    let copies = copy_effects();
    assert!(copies.contains(ReadEffect::new(0)));
    assert!(copies.contains(WriteEffect::new(1)));
    assert!(!copies.contains(WriteEffect::new(0)));

    let barriers = barrier_effects();
    assert!(barriers.contains(memory_effect()));

    let printed = print_layout_effects();
    assert!(printed.contains(debug_effect()));

    let test_aval = barrier_test_abstract_value();
    let comparison = test_aval.comparison().expect("shaped aval");
    assert!(comparison.shape.is_empty());
    assert_eq!(comparison.dtype, jax::_src::dtypes::DType::Bool);

    let sets = registered_debug_effect_sets();
    assert!(sets[0].contains(&OrderedDebugEffect));
    assert!(sets[1].contains(&DebugEffect));
    assert!(sets[2].contains(&OrderedDebugEffect));
    assert!(sets[3].contains(&DebugEffect));
    assert!(sets[4].contains(&DebugEffect));
}
