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

#[test]
fn copy_param_extraction() {
    use std::sync::Arc;

    use jax::_src::core::{AbstractValueRef, ShapedArray};
    use jax::_src::dtypes::DType;
    use jax::_src::pallas::mosaic_gpu::core::{Im2ColTransform, UnswizzleRef};
    use jax::_src::pallas::mosaic_gpu::primitives::{
        GmemTransformKind, IM2COL_INDEXING_ERROR, extract_gmem_copy_params,
        extract_im2col_copy_params, extract_smem_copy_params,
    };
    use jax::_src::state::types::{Transform, TransposeTransform};

    let transform = Im2ColTransform::new(vec![2, 2], vec![(0, 0), (0, 0)]).unwrap();
    let params = extract_im2col_copy_params(
        &[2, 4, 4, 8],
        &transform,
        4,
        0,
        &[1, 0],
        true,
    )
    .unwrap();
    assert_eq!(params.window_start_bounds, vec![(0isize, -1isize), (0, -1)]);
    assert_eq!(params.start_indices, vec![0, 1, 1, 0]);
    assert_eq!(params.filter_offsets, vec![1, 0]);
    assert!(source_error(
        extract_im2col_copy_params(&[2, 4, 4, 8], &transform, 0, 0, &[], false).unwrap_err()
    )
    .message()
    .contains(IM2COL_INDEXING_ERROR));

    let multicast = GmemTransformKind::Multicast {
        collective_axes: vec!["x".to_owned()],
    };
    assert!(source_error(
        extract_gmem_copy_params(&[multicast.clone()], false, None).unwrap_err()
    )
    .message()
    .contains("Multicast refs are not supported by this primitive."));
    assert!(source_error(
        extract_gmem_copy_params(&[multicast.clone()], true, None).unwrap_err()
    )
    .message()
    .contains("JAX device mesh is required by multicast copies, but not defined."));
    assert!(source_error(
        extract_gmem_copy_params(&[multicast.clone()], true, Some(&["x".to_owned(), "y".to_owned()]))
            .unwrap_err()
    )
    .message()
    .contains("Only collective_axes that include all JAX device mesh  axes are supported"));
    assert!(extract_gmem_copy_params(
        &[GmemTransformKind::Peer, multicast, GmemTransformKind::Indexer],
        true,
        Some(&["x".to_owned()])
    )
    .is_ok());
    assert!(source_error(
        extract_gmem_copy_params(&[GmemTransformKind::Other("transpose".to_owned())], false, None)
            .unwrap_err()
    )
    .message()
    .contains("Non-indexing transforms on GMEM refs are not implemented."));

    let aval = AbstractValueRef::new(ShapedArray::new(
        vec![num_bigint::BigInt::from(8)],
        DType::Float32,
        false,
    ));
    let empty = extract_smem_copy_params(&aval, &[]).unwrap();
    assert_eq!(empty.0, None);
    assert!(empty.1.is_empty());
    let unswizzle: Arc<dyn Transform> = Arc::new(UnswizzleRef { swizzle: 64 });
    let (swizzle, reversed) = extract_smem_copy_params(&aval, &[unswizzle]).unwrap();
    assert_eq!(swizzle, Some(64));
    assert!(reversed.is_empty());
    let transpose: Arc<dyn Transform> = Arc::new(TransposeTransform {
        permutation: vec![1, 0],
    });
    let (swizzle, reversed) = extract_smem_copy_params(&aval, &[transpose]).unwrap();
    assert_eq!(swizzle, None);
    assert_eq!(reversed.len(), 1);
}

#[test]
fn barrier_base_index_and_gmem_slice() {
    use jax::_src::pallas::mosaic_gpu::primitives::{
        BarrierIndex, BarrierTransform, GmemSlicePart, barrier_base_index, split_gmem_slice,
    };

    assert_eq!(barrier_base_index(&[2, 3, 4], &[]).unwrap(), None);
    // strides for [2,3,4] are [12, 4, 1].
    let int_only = [BarrierTransform::Indexer(vec![
        BarrierIndex::Int(1),
        BarrierIndex::Int(2),
        BarrierIndex::Int(3),
    ])];
    assert_eq!(barrier_base_index(&[2, 3, 4], &int_only).unwrap(), Some(12 + 8 + 3));
    let sliced = [BarrierTransform::Indexer(vec![
        BarrierIndex::Slice {
            start: Some(1),
            stride: Some(1),
        },
        BarrierIndex::Int(2),
    ])];
    // The popped stride affects later transforms, not the current term.
    assert_eq!(barrier_base_index(&[2, 3, 4], &sliced).unwrap(), Some(12 + 8));
    assert!(source_error(
        barrier_base_index(
            &[2],
            &[BarrierTransform::Indexer(vec![BarrierIndex::Slice {
                start: Some(0),
                stride: Some(2),
            }])]
        )
        .unwrap_err()
    )
    .message()
    .contains("Barrier does not support slice with `stride != 1`"));
    assert!(source_error(
        barrier_base_index(
            &[2],
            &[BarrierTransform::Indexer(vec![BarrierIndex::Slice {
                start: None,
                stride: None,
            }])]
        )
        .unwrap_err()
    )
    .message()
    .contains("Barrier can only be indexed with integers or slices, got None"));
    assert!(source_error(
        barrier_base_index(&[2], &[BarrierTransform::Other("transpose".to_owned())]).unwrap_err()
    )
    .message()
    .contains("Barrier does not support arbitrary transforms"));

    let parts = [
        GmemSlicePart::StaticSlice { start: 2, stop: 6 },
        GmemSlicePart::StaticSlice { start: 0, stop: 4 },
    ];
    assert_eq!(split_gmem_slice(&parts).unwrap(), (vec![2, 0], vec![4, 4]));
    assert!(matches!(
        split_gmem_slice(&[GmemSlicePart::Ir("value".to_owned())]),
        Err(CoreIrError::UnsupportedProvider { .. })
    ));
}

#[test]
fn primitive_integer_boundaries_reject_overflow() {
    use jax::_src::core::SourceErrorClass;
    use jax::_src::dtypes::DType;
    use jax::_src::pallas::mosaic_gpu::primitives::{
        BarrierTransform, CopyOperand, GmemToSmemOptions, GmemSlicePart,
        barrier_base_index, copy_gmem_to_smem_checks, split_gmem_slice,
    };

    let operand = |space, shape: &[usize]| CopyOperand {
        memory_space: Some(space),
        dtype: DType::Float32,
        shape: shape.to_vec(),
        aval_repr: "Ref".to_owned(),
    };
    let src = operand(MemorySpace::Gmem, &[usize::MAX, 2]);
    let dst = operand(MemorySpace::Smem, &[usize::MAX, 2]);
    let options = GmemToSmemOptions {
        partition_axis: Some(0),
        axis_size: 2,
        ..Default::default()
    };
    let error = source_error(copy_gmem_to_smem_checks(&src, &dst, &options).unwrap_err());
    assert_eq!(error.class(), SourceErrorClass::OverflowError);

    let error = source_error(
        barrier_base_index(
            &[usize::MAX, 2],
            &[BarrierTransform::Indexer(Vec::new())],
        )
        .unwrap_err(),
    );
    assert_eq!(error.class(), SourceErrorClass::OverflowError);

    let error = source_error(
        split_gmem_slice(&[GmemSlicePart::StaticSlice {
            start: isize::MIN,
            stop: isize::MAX,
        }])
        .unwrap_err(),
    );
    assert_eq!(error.class(), SourceErrorClass::OverflowError);
}
