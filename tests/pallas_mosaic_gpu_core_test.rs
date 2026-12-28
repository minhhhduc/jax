//! Port checks for the `jax/_src/pallas/mosaic_gpu/core.py` data model.

use jax::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use jax::_src::dtypes::DType;
use jax::_src::pallas::mosaic_gpu::core::{
    CompilerParams, IndexPart, LANE_X_WARP_SEMANTICS, LANE_X_WG_SEMANTICS, MAX_COLLECTIVE_IDS,
    MemorySpace, PrimitiveSemantics, RefShape, SMEM_ALIGNMENT, SemaphoreType, TraceScope,
    WG_X_WARP_SEMANTICS, WG_X_WG_SEMANTICS, align_to, is_trivial_index, ref_group_size,
};
use jax::_src::pallas::mosaic_gpu::lowering::LoweringSemantics;

fn source_error(error: CoreIrError) -> SourceError {
    match error {
        CoreIrError::Source(error) => error,
        other => panic!("expected a source error, got {other:?}"),
    }
}

#[test]
fn trivial_indices_select_whole_dimensions() {
    let shape = [2usize, 3];
    assert!(is_trivial_index(&[IndexPart::Ellipsis], &shape));
    assert!(is_trivial_index(
        &[IndexPart::Full, IndexPart::Full],
        &shape
    ));
    let whole = IndexPart::Slice {
        start: Some(0),
        stop: Some(3),
        step: Some(1),
    };
    assert!(is_trivial_index(&[IndexPart::Full, whole], &shape));
    assert!(!is_trivial_index(
        &[
            IndexPart::Full,
            IndexPart::Slice {
                start: Some(1),
                stop: Some(3),
                step: Some(1)
            }
        ],
        &shape
    ));
    assert!(!is_trivial_index(
        &[
            IndexPart::Full,
            IndexPart::Slice {
                start: None,
                stop: None,
                step: Some(2)
            }
        ],
        &shape
    ));
    assert!(is_trivial_index(&[whole], &[3]));
    assert!(!is_trivial_index(&[whole], &shape));
}

#[test]
fn enum_values_and_semantics_constants() {
    assert_eq!(MemorySpace::Gmem.as_str(), "gmem");
    assert_eq!(MemorySpace::Smem.as_str(), "smem");
    assert_eq!(MemorySpace::Tmem.as_str(), "tmem");
    assert_eq!(MemorySpace::Regs.as_str(), "regs");
    assert_eq!(SemaphoreType::Regular.as_str(), "regular");
    assert_eq!(SemaphoreType::Barrier.as_str(), "barrier");
    assert_eq!(TraceScope::Warp.as_str(), "warp");
    assert_eq!(TraceScope::Warpgroup.as_str(), "warpgroup");

    assert_eq!(
        LANE_X_WG_SEMANTICS,
        (LoweringSemantics::Lane, PrimitiveSemantics::Warpgroup)
    );
    assert_eq!(
        LANE_X_WARP_SEMANTICS,
        (LoweringSemantics::Lane, PrimitiveSemantics::Warp)
    );
    assert_eq!(
        WG_X_WG_SEMANTICS,
        (LoweringSemantics::Warpgroup, PrimitiveSemantics::Warpgroup)
    );
    assert_eq!(
        WG_X_WARP_SEMANTICS,
        (LoweringSemantics::Warpgroup, PrimitiveSemantics::Warp)
    );
    assert_eq!(MAX_COLLECTIVE_IDS, 32);
}

#[test]
fn compiler_param_defaults_and_validation() {
    let params = CompilerParams::default();
    assert!(!params.approx_math);
    assert_eq!(params.max_concurrent_steps, 1);
    assert_eq!(params.reduction_scratch_bytes, 2048);
    assert_eq!(params.profile_trace_scope, TraceScope::Warpgroup);
    assert_eq!(params.lowering_semantics, LoweringSemantics::Warpgroup);
    assert!(!params.profile_bounds_check);
    assert!(params.validate().is_ok());

    let in_range = CompilerParams {
        collective_id: Some(31),
        ..CompilerParams::default()
    };
    assert!(in_range.validate().is_ok());
    let out_of_range = CompilerParams {
        collective_id: Some(32),
        ..CompilerParams::default()
    };
    assert!(
        source_error(out_of_range.validate().unwrap_err())
            .message()
            .contains("collective_id must be in [0, 32), got 32")
    );

    let only_space = CompilerParams {
        profile_space: 8,
        ..CompilerParams::default()
    };
    assert!(
        source_error(only_space.validate().unwrap_err())
            .message()
            .contains("Either both profile_space and profile_dir must be set, or neither.")
    );
    let only_dir = CompilerParams {
        profile_dir: "/tmp/trace".to_owned(),
        ..CompilerParams::default()
    };
    assert!(only_dir.validate().is_err());
    let both = CompilerParams {
        profile_space: 8,
        profile_dir: "/tmp/trace".to_owned(),
        ..CompilerParams::default()
    };
    assert!(both.validate().is_ok());
}

#[test]
fn ref_group_size_aligns_and_validates() {
    let first = RefShape {
        shape: &[4],
        dtype: DType::Float32,
    };
    let second = RefShape {
        shape: &[4],
        dtype: DType::Float32,
    };
    assert_eq!(
        ref_group_size(&[first, second]).unwrap(),
        SMEM_ALIGNMENT + 16
    );
    let int8 = RefShape {
        shape: &[3],
        dtype: DType::Int8,
    };
    assert_eq!(ref_group_size(&[int8]).unwrap(), 3);

    let boolean = RefShape {
        shape: &[8],
        dtype: DType::Bool,
    };
    assert!(
        source_error(ref_group_size(&[boolean]).unwrap_err())
            .message()
            .contains("Unsupported dtype: bool")
    );
    let complex = RefShape {
        shape: &[2],
        dtype: DType::Complex64,
    };
    assert!(ref_group_size(&[complex]).is_err());

    let subbyte = RefShape {
        shape: &[1],
        dtype: DType::Int4,
    };
    assert!(
        source_error(ref_group_size(&[subbyte]).unwrap_err())
            .message()
            .contains("Only byte-aligned shapes are supported. Got shape: int4[1]")
    );

    assert_eq!(align_to(100, 1024).unwrap(), 1024);
    assert_eq!(align_to(1024, 1024).unwrap(), 1024);
    assert_eq!(align_to(0, 7).unwrap(), 0);
    assert_eq!(align_to(-2000, 1024).unwrap(), -1024);
    assert!(align_to(0, 0).is_err());
}

#[test]
fn mosaic_gpu_contract_boundaries_return_source_errors() {
    assert_eq!(
        source_error(align_to(i64::MAX, 1024).unwrap_err()).class(),
        SourceErrorClass::OverflowError
    );
    assert_eq!(
        source_error(
            ref_group_size(&[RefShape {
                shape: &[usize::MAX],
                dtype: DType::Int8,
            }])
            .unwrap_err()
        )
        .class(),
        SourceErrorClass::OverflowError
    );

    use jax::_src::core::{AbstractValueRef, ShapedArray};
    use jax::_src::pallas::mosaic_gpu::core::{Im2ColTransform, TilingTransform};
    use jax::_src::state::types::Transform;
    let negative_shape = AbstractValueRef::new(ShapedArray::new(
        vec![num_bigint::BigInt::from(-1)],
        DType::Float32,
        false,
    ));
    assert!(
        source_error(
            TilingTransform { tiling: vec![1] }
                .transform_type(&negative_shape)
                .unwrap_err()
        )
        .message()
        .contains("Shape dimensions must be non-negative")
    );

    let oversized_shape = AbstractValueRef::new(ShapedArray::new(
        vec![
            num_bigint::BigInt::from(1),
            num_bigint::BigInt::from(usize::MAX),
            num_bigint::BigInt::from(1),
        ],
        DType::Float32,
        false,
    ));
    assert_eq!(
        source_error(
            Im2ColTransform::new(vec![1], vec![(0, 0)])
                .unwrap()
                .transform_type(&oversized_shape)
                .unwrap_err()
        )
        .class(),
        SourceErrorClass::OverflowError
    );
}

#[test]
fn ref_union_unions_smem_groups() {
    use jax::_src::pallas::mosaic_gpu::core::{GPURefSpec, new_ref_union};

    let float_group = vec![
        GPURefSpec {
            shape: vec![4],
            dtype: DType::Float32,
            memory_space: MemorySpace::Smem,
        },
        GPURefSpec {
            shape: vec![8],
            dtype: DType::Int8,
            memory_space: MemorySpace::Smem,
        },
    ];
    // 16 byte-aligned starts + 8 bytes for the second ref.
    let int_group = vec![GPURefSpec {
        shape: vec![3],
        dtype: DType::Int8,
        memory_space: MemorySpace::Smem,
    }];
    let union = new_ref_union(&[float_group, int_group]).unwrap();
    assert_eq!(union.shape, vec![SMEM_ALIGNMENT + 8]);
    assert_eq!(union.dtype, DType::Int8);
    assert_eq!(union.memory_space, MemorySpace::Smem);
    assert_eq!(union.collective, None);
    assert_eq!(union.refs.len(), 2);

    let tmem = vec![GPURefSpec {
        shape: vec![128, 8],
        dtype: DType::Int32,
        memory_space: MemorySpace::Tmem,
    }];
    assert!(matches!(
        new_ref_union(&[tmem.clone()]),
        Err(CoreIrError::UnsupportedProvider { .. })
    ));

    let smem = vec![GPURefSpec {
        shape: vec![4],
        dtype: DType::Float32,
        memory_space: MemorySpace::Smem,
    }];
    assert!(
        source_error(new_ref_union(&[smem, tmem]).unwrap_err())
            .message()
            .contains(
                "All aliased Refs must have the same memory space (SMEM or TMEM). Got [smem, tmem]."
            )
    );

    assert!(
        source_error(new_ref_union(&[]).unwrap_err())
            .message()
            .contains("RefUnion requires at least one aliased reference")
    );
}

#[test]
fn swizzle_and_batch_transforms() {
    use jax::_src::core::{AbstractValueRef, ShapedArray};
    use jax::_src::pallas::mosaic_gpu::core::{
        CollapseLeadingBatchDimensionsTransform, ExpandLeadingBatchDimensionsTransform,
        IdentityTransform, SwizzleTransform,
    };
    use jax::_src::state::types::{ReshapeTransform, Transform, TransposeTransform};

    fn aval(shape: &[usize]) -> AbstractValueRef {
        AbstractValueRef::new(ShapedArray::new(
            shape
                .iter()
                .map(|&dim| num_bigint::BigInt::from(dim))
                .collect(),
            DType::Float32,
            false,
        ))
    }
    fn shape_of(value: &AbstractValueRef) -> Vec<num_bigint::BigInt> {
        value.comparison().expect("shaped aval").shape
    }

    assert!(
        source_error(SwizzleTransform::new(48).unwrap_err())
            .message()
            .contains("Swizzle 48 is not supported. Only 32, 64 and 128 are accepted.")
    );
    let swizzle = SwizzleTransform::new(32).unwrap();
    assert_eq!(
        SwizzleTransform::swizzle_elems(32, DType::Float32).unwrap(),
        8
    );
    assert!(swizzle.transform_type(&aval(&[4, 8])).is_ok());
    assert!(
        source_error(swizzle.transform_type(&aval(&[4, 7])).unwrap_err())
            .message()
            .contains("requires the trailing dimension to be of size 8")
    );

    assert!(swizzle.undo(&aval(&[8])).is_ok());
    let unswizzle = unswizzle_of(&swizzle);
    assert!(
        unswizzle
            .commute_transpose(&TransposeTransform {
                permutation: vec![0, 1]
            })
            .is_ok()
    );
    assert!(
        source_error(
            unswizzle
                .commute_transpose(&TransposeTransform {
                    permutation: vec![1, 0]
                })
                .unwrap_err()
        )
        .message()
        .contains("Can't transpose the swizzled dimension.")
    );
    assert!(
        unswizzle
            .commute_reshape(
                &aval(&[4, 8]),
                &ReshapeTransform {
                    shape: vec![num_bigint::BigInt::from(4), num_bigint::BigInt::from(8)]
                }
            )
            .is_ok()
    );
    assert!(
        source_error(
            unswizzle
                .commute_reshape(
                    &aval(&[4, 7]),
                    &ReshapeTransform {
                        shape: vec![num_bigint::BigInt::from(4)]
                    }
                )
                .unwrap_err()
        )
        .message()
        .contains("not divisible by swizzle elements 8")
    );

    let collapsed = CollapseLeadingBatchDimensionsTransform
        .transform_type(&aval(&[2, 3, 4, 8]))
        .unwrap();
    assert_eq!(
        shape_of(&collapsed),
        vec![4, 48]
            .into_iter()
            .map(num_bigint::BigInt::from)
            .collect::<Vec<_>>()
    );
    assert!(
        source_error(
            CollapseLeadingBatchDimensionsTransform
                .transform_type(&aval(&[4]))
                .unwrap_err()
        )
        .message()
        .contains("Unsupported ndim: 1")
    );
    let undo = CollapseLeadingBatchDimensionsTransform
        .undo(&aval(&[2, 3, 4, 8]))
        .unwrap();
    assert_eq!(
        shape_of(&undo.transform_type(&aval(&[4, 48])).unwrap()),
        vec![2, 3, 4, 8]
            .into_iter()
            .map(num_bigint::BigInt::from)
            .collect::<Vec<_>>()
    );
    let expand = ExpandLeadingBatchDimensionsTransform {
        batch_shape: vec![2, 3],
    };
    assert_eq!(
        shape_of(&expand.transform_type(&aval(&[4, 48])).unwrap()),
        vec![2, 3, 4, 8]
            .into_iter()
            .map(num_bigint::BigInt::from)
            .collect::<Vec<_>>()
    );
    assert!(
        source_error(expand.transform_type(&aval(&[4, 47])).unwrap_err())
            .message()
            .contains("must be divisible by batch_size 6")
    );
    assert!(
        source_error(expand.transform_type(&aval(&[4, 8, 2])).unwrap_err())
            .message()
            .contains("Unsupported shape")
    );

    let identity = IdentityTransform;
    assert!(identity.transform_type(&aval(&[4])).is_ok());
    assert!(identity.undo(&aval(&[4])).is_ok());
}

#[test]
fn barriers_and_gpu_block_spec_validation() {
    use jax::_src::pallas::mosaic_gpu::core::{Barrier, ClusterBarrier, validate_gpu_block_spec};

    let barrier = Barrier::new(2, vec![3], true).unwrap();
    assert_eq!(barrier.num_arrivals, 2);
    assert_eq!(barrier.num_barriers, vec![3]);
    assert!(barrier.orders_tensor_core);
    assert!(
        source_error(Barrier::new(0, vec![], false).unwrap_err())
            .message()
            .contains("Num arrivals must be at least 1, but got 0")
    );
    assert!(
        source_error(barrier.get_array_aval())
            .message()
            .contains("Barriers are not arrays")
    );
    assert!(matches!(
        barrier.get_ref_aval(),
        CoreIrError::UnsupportedProvider { .. }
    ));

    let cluster = ClusterBarrier::new(vec![vec!["x".to_owned()]], vec![2], 1, false, true).unwrap();
    assert_eq!(cluster.collective_axes, vec![vec!["x".to_owned()]]);
    assert!(
        source_error(cluster.get_array_aval())
            .message()
            .contains("Cluster barriers are not arrays")
    );
    assert!(
        source_error(ClusterBarrier::new(vec![], vec![], 0, false, false).unwrap_err())
            .message()
            .contains("Num arrivals must be at least 1")
    );

    assert!(
        source_error(validate_gpu_block_spec(true, 0).unwrap_err())
            .message()
            .contains("collective_axes is not supported in pallas_call.")
    );
    assert!(validate_gpu_block_spec(false, 1).is_err());
    assert!(validate_gpu_block_spec(false, 0).is_ok());
}
fn unswizzle_of(
    swizzle: &jax::_src::pallas::mosaic_gpu::core::SwizzleTransform,
) -> jax::_src::pallas::mosaic_gpu::core::UnswizzleRef {
    jax::_src::pallas::mosaic_gpu::core::UnswizzleRef {
        swizzle: swizzle.swizzle,
    }
}

#[test]
fn im2col_and_extract_aliased_ref() {
    use std::sync::Arc;

    use jax::_src::core::{AbstractValueRef, CoreIrValue, ShapedArray};
    use jax::_src::pallas::mosaic_gpu::core::{ExtractAliasedRef, Im2ColTransform, im2col_ref};
    use jax::_src::state::types::{RefTarget, Transform, TransformedRef};

    fn aval(shape: &[usize], dtype: DType) -> AbstractValueRef {
        AbstractValueRef::new(ShapedArray::new(
            shape
                .iter()
                .map(|&dim| num_bigint::BigInt::from(dim))
                .collect(),
            dtype,
            false,
        ))
    }
    fn shape_of(value: &AbstractValueRef) -> Vec<num_bigint::BigInt> {
        value.comparison().expect("shaped aval").shape
    }

    assert!(
        source_error(Im2ColTransform::new(vec![1, 1, 1, 1], vec![(0, 0); 4]).unwrap_err())
            .message()
            .contains("im2col_ref requires 1, 2, or 3 spatial dimensions, got 4")
    );
    assert!(
        source_error(Im2ColTransform::new(vec![1, 1], vec![(0, 0)]).unwrap_err())
            .message()
            .contains("Expected 2 (pad_lo, pad_hi) pairs in padding, got 1")
    );
    assert!(
        source_error(Im2ColTransform::new(vec![0], vec![(0, 0)]).unwrap_err())
            .message()
            .contains("window_shape[0] must be in [1, 65536] with 1 spatial dims, got 0")
    );
    assert!(
        source_error(Im2ColTransform::new(vec![2], vec![(-1, 0)]).unwrap_err())
            .message()
            .contains("padding[0] must be non-negative, got (-1, 0)")
    );
    assert!(
        source_error(Im2ColTransform::new(vec![2], vec![(40000, 0)]).unwrap_err())
            .message()
            .contains("padding[0][0] must be at most 32768 with 1 spatial dims, got 40000")
    );
    assert!(
        source_error(Im2ColTransform::new(vec![4], vec![(0, 40000)]).unwrap_err())
            .message()
            .contains("padding[0][1] must be in")
    );

    let one_d = Im2ColTransform::new(vec![3], vec![(1, 1)]).unwrap();
    assert_eq!(one_d.window_start_bounds(), vec![(-1isize, -1isize)]);
    assert_eq!(one_d.spatial_out_shape(&[2, 5, 4]).unwrap(), vec![5]);
    assert_eq!(
        shape_of(
            &one_d
                .transform_type(&aval(&[2, 5, 4], DType::Float32))
                .unwrap()
        ),
        vec![10, 3, 4]
            .into_iter()
            .map(num_bigint::BigInt::from)
            .collect::<Vec<_>>()
    );
    assert!(
        source_error(
            one_d
                .transform_type(&aval(&[2, 5], DType::Float32))
                .unwrap_err()
        )
        .message()
        .contains("requires a rank-3 (N, *spatial, C) reference")
    );
    assert!(
        source_error(
            Im2ColTransform::new(vec![3], vec![(0, 0)])
                .unwrap()
                .transform_type(&aval(&[2, 1, 4], DType::Float32))
                .unwrap_err()
        )
        .message()
        .contains("has non-positive output size -1")
    );

    let two_d = Im2ColTransform::new(vec![2, 2], vec![(0, 0), (0, 0)]).unwrap();
    assert_eq!(
        shape_of(
            &two_d
                .transform_type(&aval(&[2, 4, 4, 8], DType::Float32))
                .unwrap()
        ),
        vec![18, 2, 2, 8]
            .into_iter()
            .map(num_bigint::BigInt::from)
            .collect::<Vec<_>>()
    );

    let value: CoreIrValue = Arc::new(
        jax::_src::ndarray_host::NdArrayValue::scalar(jax::_src::ndarray_host::NdArrayScalar::F32(0.0))
            .unwrap(),
    );
    let reference = TransformedRef::new(RefTarget::Single(value), Vec::new()).unwrap();
    let view = im2col_ref(
        &reference,
        &aval(&[2, 4, 4, 8], DType::Float32),
        vec![2, 2],
        None,
    )
    .unwrap();
    assert_eq!(view.transforms().len(), 1);
    assert!(
        source_error(
            im2col_ref(
                &view,
                &aval(&[2, 4, 4, 8], DType::Float32),
                vec![2, 2],
                None
            )
            .unwrap_err()
        )
        .message()
        .contains("im2col_ref must be applied to an untransformed reference")
    );

    let extract = ExtractAliasedRef::from_ref(DType::Int8, vec![16], 8, 2);
    let extracted = extract.transform_type(&aval(&[4], DType::Float32)).unwrap();
    assert_eq!(extracted.comparison().unwrap().dtype, DType::Int8);
    assert_eq!(
        shape_of(&extracted),
        vec![16]
            .into_iter()
            .map(num_bigint::BigInt::from)
            .collect::<Vec<_>>()
    );
    assert_eq!(extract.alias_group_idx, 2);
}

#[test]
fn gpu_memory_ref_and_ref_union_properties() {
    use std::sync::Arc;

    use jax::_src::pallas::mosaic_gpu::core::{GPUMemoryRef, RefUnion, TilingTransform};

    let smem = GPUMemoryRef::new(
        vec![4, 8],
        DType::Float32,
        MemorySpace::Smem,
        vec![],
        None,
        None,
    )
    .unwrap();
    assert_eq!(smem.get_ref_transforms().len(), 0);
    assert!(matches!(
        smem.get_ref_aval(),
        CoreIrError::UnsupportedProvider { .. }
    ));
    assert!(
        source_error(
            GPUMemoryRef::new(
                vec![4],
                DType::Float32,
                MemorySpace::Smem,
                vec![],
                Some(8),
                None
            )
            .unwrap_err()
        )
        .message()
        .contains("(self.layout is not None) == is_tmem")
    );
    assert!(
        source_error(
            GPUMemoryRef::new(
                vec![4],
                DType::Float32,
                MemorySpace::Smem,
                vec![],
                None,
                Some(false)
            )
            .unwrap_err()
        )
        .message()
        .contains("(self.collective is not None) == is_tmem")
    );
    assert!(
        GPUMemoryRef::new(
            vec![4],
            DType::Int32,
            MemorySpace::Tmem,
            vec![],
            None,
            Some(false)
        )
        .is_err()
    );
    let tmem = GPUMemoryRef::new(
        vec![128, 8],
        DType::Int32,
        MemorySpace::Tmem,
        vec![Arc::new(TilingTransform { tiling: vec![8] })],
        Some(8),
        Some(false),
    )
    .unwrap();
    assert_eq!(tmem.get_ref_transforms().len(), 1);
    assert_eq!(tmem.layout_cols, Some(8));

    let union = RefUnion {
        refs: vec![],
        shape: vec![16],
        dtype: DType::Int8,
        memory_space: MemorySpace::Tmem,
        collective: None,
    };
    assert!(matches!(
        union.layout(),
        Err(CoreIrError::UnsupportedProvider { .. })
    ));
    assert_eq!(union.collective(&[true, true]).unwrap(), true);
    assert!(
        source_error(union.collective(&[true, false]).unwrap_err())
            .message()
            .contains("all(ref.collective == first_ref.collective")
    );
    assert!(union.collective(&[]).is_err());
    let smem_union = RefUnion {
        memory_space: MemorySpace::Smem,
        ..union
    };
    assert!(
        source_error(smem_union.layout().unwrap_err())
            .message()
            .contains("layout attribute is only defined for TMEM refs")
    );
    assert!(
        source_error(smem_union.collective(&[true]).unwrap_err())
            .message()
            .contains("collective attribute is only defined for TMEM refs")
    );
}

#[test]
fn flatten_ref_union_smem_offsets() {
    use jax::_src::pallas::mosaic_gpu::core::{
        GPURefSpec, RefUnion, flatten_ref_union, new_ref_union,
    };

    let first_group = vec![
        GPURefSpec {
            shape: vec![4],
            dtype: DType::Float32,
            memory_space: MemorySpace::Smem,
        },
        GPURefSpec {
            shape: vec![8],
            dtype: DType::Int8,
            memory_space: MemorySpace::Smem,
        },
    ];
    let second_group = vec![GPURefSpec {
        shape: vec![3],
        dtype: DType::Int8,
        memory_space: MemorySpace::Smem,
    }];
    let union = new_ref_union(&[first_group, second_group]).unwrap();
    let flattened = flatten_ref_union(&union).unwrap();
    assert_eq!(flattened.len(), 2);
    assert_eq!(flattened[0].len(), 2);
    assert_eq!(flattened[0][0].extract.offset, 0);
    assert_eq!(flattened[0][1].extract.offset, SMEM_ALIGNMENT);
    assert_eq!(flattened[0][0].extract.alias_group_idx, 0);
    assert_eq!(flattened[0][1].extract.alias_group_idx, 0);
    assert_eq!(flattened[1][0].extract.offset, 0);
    assert_eq!(flattened[1][0].extract.alias_group_idx, 1);

    // A union whose aval does not cover the largest group is invalid.
    let mismatched = RefUnion {
        refs: union.refs.clone(),
        shape: vec![8],
        dtype: DType::Int8,
        memory_space: MemorySpace::Smem,
        collective: None,
    };
    assert!(
        source_error(flatten_ref_union(&mismatched).unwrap_err())
            .message()
            .contains("assert union_bytes == ref_union.shape[0]")
    );

    let tmem = RefUnion {
        shape: vec![128, 8],
        memory_space: MemorySpace::Tmem,
        ..union
    };
    assert!(matches!(
        flatten_ref_union(&tmem),
        Err(CoreIrError::UnsupportedProvider { .. })
    ));
}

#[test]
fn wgmma_accumulator_ref_and_ref_extraction() {
    use std::sync::Arc;

    use jax::_src::core::{AbstractValueRef, CoreIrValue, ShapedArray};
    use jax::_src::pallas::mosaic_gpu::core::{
        TilingTransform, WGMMAAccumulatorRef, extract_ref_and_transforms,
    };
    use jax::_src::state::types::{RefTarget, TransformedRef};

    let accumulator = WGMMAAccumulatorRef::new((128, 64), WGMMAAccumulatorRef::DEFAULT_DTYPE);
    assert_eq!(accumulator.shape, (128, 64));
    assert_eq!(accumulator.dtype, DType::Float32);
    assert!(matches!(
        accumulator.get_ref_aval(),
        CoreIrError::UnsupportedProvider { .. }
    ));

    let value: CoreIrValue = Arc::new(
        jax::_src::ndarray_host::NdArrayValue::scalar(jax::_src::ndarray_host::NdArrayScalar::F32(0.0))
            .unwrap(),
    );
    let preinitialized = WGMMAAccumulatorRef::init((64, 32), DType::Float32, value.clone());
    assert!(
        source_error(preinitialized.get_ref_aval())
            .message()
            .contains("Preinitialized WGMMAAccumulatorRef only supported in pl.run_state.")
    );

    let (target, transforms) = extract_ref_and_transforms(None);
    assert!(target.is_none());
    assert!(transforms.is_empty());

    let reference = TransformedRef::new(
        RefTarget::Single(value),
        vec![Arc::new(TilingTransform { tiling: vec![8] })],
    )
    .unwrap();
    let (extracted, transforms) = extract_ref_and_transforms(Some(&reference));
    assert!(extracted.is_some());
    assert_eq!(transforms.len(), 1);
    // The extracted target keeps the original aval shape.
    let aval = AbstractValueRef::new(ShapedArray::new(
        vec![num_bigint::BigInt::from(8)],
        DType::Float32,
        false,
    ));
    assert!(transforms[0].transform_type(&aval).is_ok());
}
