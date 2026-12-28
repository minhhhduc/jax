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

#[test]
fn mosaic_gpu_distributed_descriptors_preserve_peer_and_barrier_contracts() {
    use std::sync::Arc;

    use jax::_src::core::{AbstractValueRef, CoreIrValue, ShapedArray};
    use jax::_src::dtypes::DType;
    use jax::_src::pallas::mosaic_gpu::core::{
        CompilerParams, MemorySpace, remote_ref,
    };
    use jax::_src::pallas::mosaic_gpu::lowering::get_barrier_spec;
    use jax::_src::pallas::primitives::{DeviceId, DeviceIdType};
    use jax::_src::state::types::{RefTarget, TransformedRef};

    let params = CompilerParams {
        collective_id: Some(0),
        skip_device_barrier: true,
        is_multi_process: true,
        ..CompilerParams::default()
    };
    assert!(params.validate().is_ok());
    assert!(CompilerParams {
        collective_id: Some(32),
        ..CompilerParams::default()
    }
    .validate()
    .is_err());

    let value: CoreIrValue = Arc::new(
        jax::_src::ndarray_host::NdArrayValue::scalar(jax::_src::ndarray_host::NdArrayScalar::F32(0.0))
            .unwrap(),
    );
    let reference = TransformedRef::new(RefTarget::Single(value), Vec::new()).unwrap();
    let peer = remote_ref(
        &reference,
        DeviceId {
            id_type: DeviceIdType::Logical,
            id: 1,
        },
        None,
    )
    .unwrap();
    assert!(peer.transforms()[0].is_peer_mem_ref());

    let aval = AbstractValueRef::new(ShapedArray::new(
        vec![num_bigint::BigInt::from(4)],
        DType::Float32,
        false,
    ));
    assert_eq!(MemorySpace::Gmem.as_str(), "gmem");
    assert!(aval.comparison().is_some());
    let barrier = get_barrier_spec(1, &[2, 3], false, 32);
    assert_eq!(barrier.num_arrivals, 32);
    assert_eq!(barrier.num_barriers, 6);
    assert!(!barrier.orders_tensor_core);
}

#[test]
fn mosaic_gpu_test_frontend_contracts_and_boundaries_match_source() {
    use jax::_src::dtypes::DType;
    use jax::_src::pallas::mosaic_gpu::core::{
        Barrier, CompilerParams, MemorySpace, validate_gpu_block_spec,
    };
    use jax::_src::pallas::mosaic_gpu::primitives::{
        CopyOperand, GmemToSmemOptions, copy_gmem_to_smem_checks, copy_smem_to_gmem_checks,
    };

    assert!(jax::pallas::mosaic_gpu::has_mosaic_gpu_export("Barrier"));
    assert!(jax::pallas::mosaic_gpu::has_mosaic_gpu_export("copy_gmem_to_smem"));
    assert!(matches!(
        jax::pallas::mosaic_gpu::native_boundary("pallas_call"),
        CoreIrError::UnsupportedProvider { .. }
    ));

    let params = CompilerParams {
        approx_math: true,
        collective_id: Some(7),
        skip_device_barrier: true,
        ..CompilerParams::default()
    };
    assert!(params.validate().is_ok());

    let barrier = Barrier::new(2, vec![4], false).unwrap();
    assert_eq!(barrier.num_arrivals, 2);
    assert_eq!(barrier.num_barriers, vec![4]);
    assert!(matches!(
        barrier.get_ref_aval(),
        CoreIrError::UnsupportedProvider { .. }
    ));

    let operand = |space, shape: &[usize]| CopyOperand {
        memory_space: Some(space),
        dtype: DType::Float32,
        shape: shape.to_vec(),
        aval_repr: "Ref".to_owned(),
    };
    let gmem = operand(MemorySpace::Gmem, &[4, 8]);
    let smem = operand(MemorySpace::Smem, &[4, 8]);
    assert!(copy_gmem_to_smem_checks(&gmem, &smem, &GmemToSmemOptions::default()).is_ok());
    assert!(copy_smem_to_gmem_checks(&smem, &gmem).is_ok());
    assert!(copy_smem_to_gmem_checks(&gmem, &gmem).is_err());
    assert!(validate_gpu_block_spec(false, 0).is_ok());
    assert!(validate_gpu_block_spec(true, 0).is_err());
}

#[test]
fn mosaic_gpu_lowering_pure_helpers_and_resource_estimators() {
    use std::sync::Arc;

    use num_bigint::BigInt;

    use jax::_src::core::SourceErrorClass;
    use jax::_src::dtypes::DType;
    use jax::_src::indexing::{DimValue, Slice};
    use jax::_src::pallas::mosaic_gpu::core::{BarrierType, ClusterBarrierType, MemorySpace};
    use jax::_src::pallas::mosaic_gpu::lowering::{
        AnyBarrier, AxisNames, ClusterDimension, GlobalAlloc, LoweringError, LoweringResult,
        ResourceEqn, ResourceEqnParams, ResourceEstimatorRegistry, ResourceJaxpr, SMEM, ScopedAlloc,
        compute_name_stack_updates, estimate_resources, get_cluster_barrier, is_block_local_scope,
        is_global_scope, merge_indexers, resolve_cluster_axis,
    };
    use jax::_src::state::indexing::{DimIndexer, IndexerValue, NDIndexer};
    use jax::experimental::mosaic::gpu::{Barrier, CollectiveDim, tmem_default_layout};

    assert_eq!(SMEM, MemorySpace::Smem);
    assert_eq!(LoweringError("boom".into()).to_string(), "boom");
    let result = LoweringResult {
        module_name: "k".into(),
        grid: vec![1, 1, 1],
        block: vec![128, 1, 1],
        new_out_shapes: Vec::new(),
        profiler_spec: None,
        gmem_scratch_shapes: Vec::new(),
        use_barrier_semaphore: false,
    };
    assert_eq!(result.module_name, "k");

    // AxisNames, cluster axis resolution, scope predicates, name stack diff.
    let axes = AxisNames {
        grid: vec!["gx".into(), "gy".into()],
        cluster: vec!["cx".into(), "cy".into()],
        wg: Some("wg".into()),
    };
    assert_eq!(axes.all_names(), vec!["gx", "gy", "cx", "cy", "wg"]);
    let rev = axes.reverse();
    assert_eq!(rev.grid, vec!["gy", "gx"]);
    assert_eq!(rev.cluster, vec!["cy", "cx"]);
    assert_eq!(rev.wg.as_deref(), Some("wg"));

    assert_eq!(resolve_cluster_axis(Some(&axes), "cx").unwrap(), ClusterDimension::X);
    assert_eq!(resolve_cluster_axis(Some(&axes), "cy").unwrap(), ClusterDimension::Y);
    assert!(
        source_error(resolve_cluster_axis(None, "cx").unwrap_err())
            .message
            .contains("No axis names are available")
    );
    assert!(
        source_error(resolve_cluster_axis(Some(&axes), "cz").unwrap_err())
            .message
            .contains("Unknown cluster axis cz")
    );

    assert!(is_block_local_scope(&["wg".into()], &axes));
    assert!(!is_block_local_scope(&[], &axes));
    let no_wg_axes = AxisNames {
        grid: vec!["gx".into()],
        cluster: Vec::new(),
        wg: None,
    };
    assert!(is_block_local_scope(&[], &no_wg_axes));
    assert!(is_global_scope(
        &["wg".into(), "cy".into(), "cx".into(), "gy".into(), "gx".into()],
        &axes
    ));
    assert!(!is_global_scope(&["gx".into()], &axes));

    let (popped, pushed) = compute_name_stack_updates(
        &["a".into(), "b".into(), "c".into()],
        &["a".into(), "d".into()],
    );
    assert_eq!(popped, vec!["b", "c"]);
    assert_eq!(pushed, vec!["d"]);

    // Cluster barrier descriptor.
    let cb = get_cluster_barrier(
        &ClusterBarrierType {
            collective_axes: vec![vec!["cx".into()], vec!["cx".into(), "cy".into()]],
            num_arrivals: 2,
            orders_tensor_core: true,
            leader_tracked: true,
        },
        &[2, 3],
        &axes,
    )
    .unwrap();
    assert_eq!(cb.num_barriers, 6);
    assert_eq!(cb.arrival_count, 2);
    assert!(cb.orders_tensor_core && cb.leader_tracked);
    assert_eq!(
        cb.collective_dims,
        vec![
            CollectiveDim::Dim("x".into()),
            CollectiveDim::Dims(vec!["x".into(), "y".into()]),
        ]
    );

    // Resources::or_ & barriers().
    let b = AnyBarrier::Barrier(Barrier::new(1, 2, false).unwrap());
    let mut r1 = Resources::with_barrier(b.clone())
        .add(&Resources::with_barrier(b.clone()))
        .unwrap();
    r1 = r1
        .add(&Resources::with_gmem_semaphores(vec!["wg".into()], 2))
        .unwrap();
    r1 = r1
        .add(&Resources::with_gmem_semaphores(axes.all_names(), 1))
        .unwrap();
    assert_eq!(r1.barriers().len(), 2);

    let r2 = Resources::with_barrier(b)
        .add(&Resources::with_gmem_semaphores(vec!["wg".into()], 5))
        .unwrap()
        .add(&Resources::with_gmem_semaphores(axes.all_names(), 3))
        .unwrap();
    let merged = r1.or_(&r2, &axes).unwrap();
    assert_eq!(merged.barriers().len(), 2); // max(2, 1)
    assert_eq!(merged.scoped_gmem_semaphores.get(&vec!["wg".into()]), Some(&5)); // max(2, 5)
    assert_eq!(merged.scoped_gmem_semaphores.get(&axes.all_names()), Some(&4)); // 1 + 3
    let bad_scope = Resources::with_gmem_semaphores(vec!["gx".into()], 1);
    assert_eq!(
        source_error(r1.or_(&bad_scope, &axes).unwrap_err()).class(),
        SourceErrorClass::RuntimeError
    );

    // Resource estimation framework across all registered primitives.
    let env = ResourceEstimatorContext {
        reduction_scratch_bytes: 512,
        lowering_semantics: LoweringSemantics::Warpgroup,
    }
    .with_axis_names(axes.clone());

    let layout = tmem_default_layout(1).unwrap();
    let scoped = ResourceEqn::new(
        "run_scoped",
        ResourceEqnParams::RunScoped {
            allocs: vec![
                ScopedAlloc::Barrier {
                    barrier_type: BarrierType {
                        num_arrivals: 1,
                        orders_tensor_core: false,
                    },
                    shape: vec![2],
                },
                ScopedAlloc::Smem {
                    shape: vec![64],
                    dtype: DType::Float32,
                },
                ScopedAlloc::Tmem {
                    physical_shape: vec![128, 16],
                    dtype: DType::Float32,
                    layout,
                    collective: false,
                },
                ScopedAlloc::TmemUnion {
                    shape: vec![128, 24],
                    collective: true,
                },
                ScopedAlloc::Regs,
                ScopedAlloc::GmemSemaphore { shape: vec![3] },
            ],
            collective_axes: vec!["wg".into()],
            jaxpr: ResourceJaxpr {
                eqns: vec![ResourceEqn::new("reduce_sum", ResourceEqnParams::None)],
            },
        },
    );
    let cond = ResourceEqn::new(
        "cond",
        ResourceEqnParams::Branches(vec![
            ResourceJaxpr { eqns: vec![scoped] },
            ResourceJaxpr {
                eqns: vec![ResourceEqn::new(
                    "get_global",
                    ResourceEqnParams::GetGlobal(GlobalAlloc::GmemSemaphore { size: 4 }),
                )],
            },
        ]),
    );
    let top = ResourceJaxpr {
        eqns: vec![
            ResourceEqn::new("scan", ResourceEqnParams::SingleJaxpr(ResourceJaxpr { eqns: vec![cond] })),
            ResourceEqn::new(
                "while",
                ResourceEqnParams::While {
                    cond_jaxpr: ResourceJaxpr::default(),
                    body_jaxpr: ResourceJaxpr {
                        eqns: vec![ResourceEqn::new("reduce_max", ResourceEqnParams::None)],
                    },
                },
            ),
            ResourceEqn::new("pjit", ResourceEqnParams::SingleJaxpr(ResourceJaxpr::default())),
            ResourceEqn::new(
                "eval_jaxpr",
                ResourceEqnParams::EvalJaxpr {
                    call_jaxpr: ResourceJaxpr::default(),
                    has_consts: false,
                },
            ),
            ResourceEqn::new(
                "mpmd_map",
                ResourceEqnParams::MpmdMap(vec![ResourceJaxpr::default()]),
            ),
            ResourceEqn::new("run_state", ResourceEqnParams::SingleJaxpr(ResourceJaxpr::default())),
            ResourceEqn::new("noop_prim", ResourceEqnParams::None),
        ],
    };
    let est = estimate_resources(&env, &top).unwrap();
    assert_eq!(est.smem_scratch_bytes, 2048); // 1024 (smem) + 1024 (reduce)
    assert_eq!(est.tmem_scratch_cols, 16);
    assert_eq!(est.tmem_collective_scratch_cols, 24);
    assert_eq!(est.barriers().len(), 1);
    assert_eq!(est.scoped_gmem_semaphores.get(&vec!["wg".into()]), Some(&3));
    assert_eq!(est.scoped_gmem_semaphores.get(&axes.all_names()), Some(&4));

    // Error contracts on estimators.
    let reg = ResourceEstimatorRegistry::with_default_estimators();
    assert_eq!(
        source_error(
            reg.estimate_resources(
                &env,
                &ResourceJaxpr {
                    eqns: vec![ResourceEqn::new(
                        "eval_jaxpr",
                        ResourceEqnParams::EvalJaxpr {
                            call_jaxpr: ResourceJaxpr::default(),
                            has_consts: true,
                        },
                    )],
                },
            )
            .unwrap_err()
        )
        .class(),
        SourceErrorClass::NotImplementedError
    );
    assert!(
        source_error(
            reg.estimate_resources(
                &env,
                &ResourceJaxpr {
                    eqns: vec![ResourceEqn::new(
                        "mpmd_map",
                        ResourceEqnParams::MpmdMap(vec![
                            ResourceJaxpr::default(),
                            ResourceJaxpr::default(),
                        ]),
                    )],
                },
            )
            .unwrap_err()
        )
        .message
        .contains("multiple jaxprs")
    );
    assert!(
        source_error(
            reg.estimate_resources(
                &env,
                &ResourceJaxpr {
                    eqns: vec![ResourceEqn::new(
                        "unknown_ctrl",
                        ResourceEqnParams::SingleJaxpr(ResourceJaxpr::default()),
                    )],
                },
            )
            .unwrap_err()
        )
        .message
        .contains("Resource estimation does not support unknown_ctrl")
    );
    assert!(
        source_error(
            reg.estimate_resources(
                &env,
                &ResourceJaxpr {
                    eqns: vec![ResourceEqn::new(
                        "get_global",
                        ResourceEqnParams::GetGlobal(GlobalAlloc::Other("f32[4]".into())),
                    )],
                },
            )
            .unwrap_err()
        )
        .message
        .contains("get_global only supports semaphores")
    );

    // merge_indexers contract: compose slices + int indexer removal + error cases.
    assert!(
        source_error(merge_indexers(&[]).unwrap_err())
            .message
            .contains("empty list of indexers")
    );
    let idx1 = NDIndexer::new(
        vec![
            DimIndexer::Slice(
                Slice::new(DimValue::Static(BigInt::from(2)), DimValue::Static(BigInt::from(6)), BigInt::from(1))
                    .unwrap(),
            ),
            DimIndexer::Slice(
                Slice::new(DimValue::Static(BigInt::from(1)), DimValue::Static(BigInt::from(5)), BigInt::from(1))
                    .unwrap(),
            ),
        ],
        vec![BigInt::from(10), BigInt::from(8)],
        Vec::new(),
        true,
    )
    .unwrap();
    let idx2 = NDIndexer::new(
        vec![
            DimIndexer::Int(IndexerValue::new(Arc::new(BigInt::from(3)), Vec::new())),
            DimIndexer::Slice(
                Slice::new(DimValue::Static(BigInt::from(2)), DimValue::Static(BigInt::from(3)), BigInt::from(1))
                    .unwrap(),
            ),
        ],
        vec![BigInt::from(6), BigInt::from(5)],
        Vec::new(),
        true,
    )
    .unwrap();
    let idx3 = NDIndexer::new(
        vec![DimIndexer::Slice(
            Slice::new(DimValue::Static(BigInt::from(1)), DimValue::Static(BigInt::from(2)), BigInt::from(1))
                .unwrap(),
        )],
        vec![BigInt::from(3)],
        Vec::new(),
        true,
    )
    .unwrap();
    let composed = merge_indexers(&[idx1.clone(), idx2, idx3]).unwrap();
    assert_eq!(composed.shape(), &[BigInt::from(10), BigInt::from(8)]);
    match &composed.indices()[0] {
        DimIndexer::Int(v) => assert_eq!(v.value().downcast_ref::<BigInt>(), Some(&BigInt::from(5))),
        other => panic!("expected Int(5), got {other:?}"),
    }
    match &composed.indices()[1] {
        DimIndexer::Slice(s) => {
            assert_eq!(s.start, DimValue::Static(BigInt::from(4)));
            assert_eq!(s.size, DimValue::Static(BigInt::from(2)));
        }
        other => panic!("expected Slice(4, 2, 1), got {other:?}"),
    }

    let strided = NDIndexer::new(
        vec![
            DimIndexer::Slice(
                Slice::new(DimValue::Static(BigInt::from(0)), DimValue::Static(BigInt::from(2)), BigInt::from(2))
                    .unwrap(),
            ),
            DimIndexer::Slice(
                Slice::new(DimValue::Static(BigInt::from(0)), DimValue::Static(BigInt::from(2)), BigInt::from(1))
                    .unwrap(),
            ),
        ],
        vec![BigInt::from(6), BigInt::from(5)],
        Vec::new(),
        true,
    )
    .unwrap();
    assert!(
        source_error(merge_indexers(&[idx1, strided]).unwrap_err())
            .message
            .contains("Non-unit strides")
    );
}
