use std::collections::HashMap;

use jax::_src::core::{CoreIrError, SourceError};
use jax::_src::dtypes::DType;
use jax::experimental::mosaic::gpu::{
    Barrier, KernelArgument, LayoutKind, LoweringSemantics, PtxValueType, Rounding, TMEMLayout,
    Tiling, WGSplatFragLayout, get_contiguous_strides, ptx_constraint, validate_debug_print,
    validate_kernel_arguments,
};
use jax::experimental::mosaic::gpu::constraints::{
    Constraint, ConstraintSystem, Constant, Expression, MemorySpace, RegisterLayout,
    SmemTransforms, Transpose, Variable, is_valid_assignment, reduce_expression,
};
use jax::experimental::mosaic::gpu::layout_inference::{
    ValueSite, VariableType, check_layout_assignment, is_hopper, prime_decomposition,
};
use jax::experimental::mosaic::gpu::layouts::FragmentedLayout;

fn source_error(error: CoreIrError) -> SourceError {
    match error {
        CoreIrError::Source(error) => error,
        other => panic!("expected source error, got {other:?}"),
    }
}

#[test]
fn mosaic_gpu_public_exports_and_kernel_argument_contract() {
    assert_eq!(LoweringSemantics::Lane as u8, 0);
    assert_eq!(Rounding::Up as u8, 0);
    assert_eq!(LayoutKind::Wgmma as u8, 0);
    assert_eq!(
        Tiling::new(vec![vec![8, 8]]).unwrap().tiles,
        vec![vec![8, 8]]
    );
    assert_eq!(WGSplatFragLayout { shape: vec![8, 8] }.shape, vec![8, 8]);
    assert!(matches!(Barrier::new(1, 1, false), Ok(Barrier { .. })));
    assert!(std::mem::size_of::<TMEMLayout>() > 0);

    let expected = [KernelArgument::new(vec![2, 3], DType::Float32)];
    assert!(validate_kernel_arguments("(arg0,)", "(arg0,)", &expected, &expected).is_ok());
    let wrong_shape = [KernelArgument::new(vec![3, 2], DType::Float32)];
    assert!(
        source_error(
            validate_kernel_arguments("(arg0,)", "(arg0,)", &expected, &wrong_shape).unwrap_err()
        )
        .message
        .contains("Argument shape mismatch")
    );
    let wrong_structure =
        validate_kernel_arguments("(arg0,)", "(arg0, arg1)", &expected, &expected);
    assert!(
        source_error(wrong_structure.unwrap_err())
            .message
            .contains("Invalid argument structure")
    );
}

#[test]
fn mosaic_gpu_frontend_validation_stops_before_native_ir() {
    assert_eq!(ptx_constraint(PtxValueType::Int(32)).unwrap(), "r");
    assert_eq!(get_contiguous_strides(&[2, 3, 4]).unwrap(), vec![12, 4, 1]);
    assert!(validate_debug_print(true, true, 2).is_err());
    assert!(
        source_error(validate_debug_print(false, true, 0).unwrap_err())
            .message
            .contains("non-uniform debug_print")
    );
    assert!(
        source_error(validate_debug_print(true, false, 2).unwrap_err())
            .message
            .contains("2D+ vectors")
    );
}

#[test]
fn mosaic_constraints_reduce_and_validate_frontend_contract() {
    let variable = Variable::new("v", vec![128, 128], MemorySpace::Reg);
    let layout = Constant::RegisterLayout(RegisterLayout {
        value: FragmentedLayout::WGSplatFragLayout {
            shape: vec![128, 128],
        },
    });
    let equality = Constraint::Equals {
        lhs: Expression::Variable(variable.clone()),
        rhs: Expression::Constant(layout.clone()),
    };
    let reduced = ConstraintSystem::new(HashMap::new(), vec![equality])
        .reduce()
        .unwrap();
    assert_eq!(reduced.assignments.get(&variable), Some(&layout));

    let invalid = Constant::RegisterLayout(RegisterLayout {
        value: FragmentedLayout::WGSplatFragLayout {
            shape: vec![64, 64],
        },
    });
    assert!(ConstraintSystem::new(
        HashMap::new(),
        vec![Constraint::Equals {
            lhs: Expression::Variable(variable.clone()),
            rhs: Expression::Constant(invalid),
        }],
    )
    .reduce()
    .is_err());

    let singleton = Constraint::OneOf {
        expression: Expression::Variable(variable),
        allowed: vec![layout.clone(), layout.clone()],
    };
    assert!(matches!(singleton.canonicalize(), Constraint::Equals { .. }));

    let smem = Constant::SmemTransforms(
        SmemTransforms::new(Some(vec![2, 4, 8]), Some(32)).unwrap(),
    );
    let transposed = Transpose::new(
        Expression::Constant(smem),
        vec![1, 2, 0],
    )
    .unwrap();
    let reduced = reduce_expression(&Expression::Transpose(Box::new(transposed)), &HashMap::new())
        .unwrap();
    assert_eq!(
        reduced,
        Expression::Constant(Constant::SmemTransforms(
            SmemTransforms::new(Some(vec![4, 8, 2]), Some(32)).unwrap(),
        ))
    );

    let smem_var = Variable::new("smem", vec![8, 8], MemorySpace::Smem);
    assert!(is_valid_assignment(
        &smem_var,
        &Constant::SmemTransforms(SmemTransforms::new(Some(vec![2, 4]), None).unwrap()),
    ));
    let divides = Constraint::Divides {
        expression: Expression::Constant(Constant::SmemTransforms(
            SmemTransforms::new(Some(vec![2, 2]), None).unwrap(),
        )),
        tiling_multiple: vec![4, 6],
    };
    assert_eq!(divides.holds().unwrap(), Some(true));
}

#[test]
fn mosaic_layout_inference_helpers_keep_source_errors_and_descriptors() {
    assert!(is_hopper((9, 0)));
    assert!(!is_hopper((9, 1)));
    assert_eq!(prime_decomposition(84).unwrap(), vec![2, 2, 3, 7]);
    assert!(source_error(prime_decomposition(0).unwrap_err())
        .message
        .contains("positive integer"));

    let operand = ValueSite::new("%0 = op", VariableType::Operand, 1, None).unwrap();
    assert_eq!(operand.to_string(), "%0 = op:o-1");
    let invalid = ValueSite::new("op", VariableType::Argument, 0, None).unwrap_err();
    assert!(source_error(invalid)
        .message
        .contains("region_index must be Some"));

    let variable = Variable::new("v", vec![8, 8], MemorySpace::Reg);
    let valid = Constant::RegisterLayout(RegisterLayout {
        value: FragmentedLayout::WGSplatFragLayout { shape: vec![8, 8] },
    });
    check_layout_assignment(&variable, &valid).unwrap();
    let invalid = Constant::SmemTransforms(SmemTransforms::new(None, None).unwrap());
    assert!(source_error(check_layout_assignment(&variable, &invalid).unwrap_err())
        .message
        .contains("should not be assigned"));
}

#[test]
fn mosaic_gpu_core_primitive_lowering_and_launch_contracts() {
    use jax::_src::core::SourceErrorClass;
    use jax::experimental::mosaic::gpu::core::{
        COLLECTIVE_MEMORY_SPACE, MosaicShardingContext, OPERANDS_MEMORY_SPACES_ATTR,
        RESULTS_MEMORY_SPACES_ATTR, TMEM, TmemAllocSpec, check_launch_cta_barriers,
        check_launch_tmem_allocs, memory_spaces_attr_value, mosaic_gpu_abstract_eval,
        resolve_input_output_aliases, validate_collective_id,
        validate_mosaic_gpu_lowering_contract, validate_mosaic_sharding_context,
    };
    use jax::experimental::mosaic::gpu::{
        FWD_COMPAT_IR_VERSION, is_single_process_multi_device_topology, mosaic_gpu_p,
        tmem_default_layout,
    };

    // Re-exports & primitive descriptor + abstract eval.
    assert_eq!(FWD_COMPAT_IR_VERSION, 9);
    assert!(matches!(
        is_single_process_multi_device_topology(),
        CoreIrError::UnsupportedProvider { .. }
    ));
    let prim = mosaic_gpu_p();
    assert_eq!(prim.name().unwrap(), "mosaic_gpu_p");
    assert!(prim.multiple_results());
    let avals = mosaic_gpu_abstract_eval(
        &[KernelArgument::new(vec![4, 8], DType::Float32)],
        &[KernelArgument::new(vec![2], DType::Int32)],
    );
    assert_eq!(avals.len(), 2);
    assert_eq!(avals[0].dtype(), DType::Float32);
    assert_eq!(avals[1].dtype(), DType::Int32);

    // Memory spaces attr & lowering rule validations.
    assert_eq!(COLLECTIVE_MEMORY_SPACE, 7);
    assert_eq!(OPERANDS_MEMORY_SPACES_ATTR, "operands_memory_spaces");
    assert_eq!(RESULTS_MEMORY_SPACES_ATTR, "results_memory_spaces");
    assert_eq!(memory_spaces_attr_value(&[0, 2]), "{0:7,2:7}");

    assert_eq!(
        resolve_input_output_aliases(4, 3, 2, &[]).unwrap(),
        vec![(3, 2), (2, 1)]
    );
    assert!(
        source_error(resolve_input_output_aliases(4, 3, 1, &[(0, 0)]).unwrap_err())
            .message
            .contains("mutually exclusive")
    );
    assert_eq!(validate_collective_id(Some(0)).unwrap(), Some(0));
    assert_eq!(validate_collective_id(Some(31)).unwrap(), Some(31));
    assert!(
        source_error(validate_collective_id(Some(32)).unwrap_err())
            .message
            .contains("collective_id must be in [0, 32)")
    );
    assert!(
        source_error(validate_collective_id(Some(-1)).unwrap_err())
            .message
            .contains("collective_id must be in [0, 32)")
    );

    assert_eq!(
        validate_mosaic_sharding_context(&MosaicShardingContext::SpmdMesh {
            device_ids: vec![0, 1, 2, 3],
        })
        .unwrap(),
        vec![0, 1, 2, 3]
    );
    assert_eq!(
        source_error(
            validate_mosaic_sharding_context(&MosaicShardingContext::SpmdMesh {
                device_ids: vec![1, 0],
            })
            .unwrap_err()
        )
        .class(),
        SourceErrorClass::NotImplementedError
    );
    assert_eq!(
        validate_mosaic_sharding_context(&MosaicShardingContext::SpmdAbstractMesh { size: 3 })
            .unwrap(),
        vec![0, 1, 2]
    );
    assert!(
        validate_mosaic_sharding_context(&MosaicShardingContext::ShardingContext {
            num_devices: 1,
        })
        .unwrap()
        .is_empty()
    );
    assert!(
        source_error(
            validate_mosaic_sharding_context(&MosaicShardingContext::ShardingContext {
                num_devices: 2,
            })
            .unwrap_err()
        )
        .message
        .contains("single-device meshes")
    );
    assert!(
        source_error(
            validate_mosaic_sharding_context(&MosaicShardingContext::Unsupported("Manual".into()))
                .unwrap_err()
        )
        .message
        .contains("Unsupported sharding context")
    );

    let contract = validate_mosaic_gpu_lowering_contract(
        true,
        Some(&MosaicShardingContext::SpmdMesh {
            device_ids: vec![0, 1],
        }),
        2,
        1,
        1,
        &[],
        Some(5),
        Some(&[true, false, false, true]),
    )
    .unwrap();
    assert_eq!(contract.replica_ids, vec![0, 1]);
    assert_eq!(contract.input_output_aliases, vec![(1, 1)]);
    assert_eq!(contract.collective_id, Some(5));
    assert_eq!(contract.operands_memory_spaces.as_deref(), Some("{0:7}"));
    assert_eq!(contract.results_memory_spaces.as_deref(), Some("{1:7}"));

    // Kernel argument structure wording includes args=.
    let expected = [KernelArgument::new(vec![2], DType::Float32)];
    assert!(
        source_error(validate_kernel_arguments("(a,)", "(a, b)", &expected, &expected).unwrap_err())
            .message
            .contains("(args=")
    );

    // Launch CTA barrier limit checks.
    assert_eq!(check_launch_cta_barriers(&[256, 1, 1], 13).unwrap(), 3);
    assert!(
        source_error(check_launch_cta_barriers(&[256, 1, 1], 14).unwrap_err())
            .message
            .contains("Too many CTA barriers requested: 14 requested, but only 13 available")
    );

    // Launch TMEM checks: max cols, expanded single alloc, mixed collective, odd cluster.
    assert_eq!(
        check_launch_tmem_allocs(
            &[TmemAllocSpec {
                cols: 576,
                collective: false,
            }],
            &[1, 1, 1],
            true,
        )
        .unwrap(),
        (576, false)
    );
    assert!(
        source_error(
            check_launch_tmem_allocs(
                &[TmemAllocSpec {
                    cols: 513,
                    collective: false,
                }],
                &[1, 1, 1],
                false,
            )
            .unwrap_err()
        )
        .message
        .contains("exceeds limit of 512")
    );
    assert!(
        source_error(
            check_launch_tmem_allocs(
                &[
                    TmemAllocSpec {
                        cols: 64,
                        collective: true,
                    },
                    TmemAllocSpec {
                        cols: 64,
                        collective: false,
                    },
                ],
                &[2, 1, 1],
                false,
            )
            .unwrap_err()
        )
        .message
        .contains("Can't mix collective and non-collective TMEM allocations")
    );
    assert!(
        source_error(
            check_launch_tmem_allocs(
                &[TmemAllocSpec {
                    cols: 64,
                    collective: true,
                }],
                &[3, 1, 1],
                false,
            )
            .unwrap_err()
        )
        .message
        .contains("even number of blocks")
    );

    // TMEM::with_layout delegates to tcgen05::TMEMLayout::check_type.
    let layout = tmem_default_layout(1).unwrap();
    let tmem = TMEM::with_layout((128, 64), DType::Float32, &layout, false, None).unwrap();
    assert_eq!(tmem.layout_cols, Some(64));
    assert!(
        source_error(
            TMEM::with_layout((128, 64), DType::Float32, &layout, false, Some(1)).unwrap_err()
        )
        .message
        .contains("Cannot specify both layout and packing")
    );
    assert!(
        source_error(
            TMEM::with_layout((64, 64), DType::Float32, &layout, false, None).unwrap_err()
        )
        .message
        .contains("not divisible into tiles")
    );
}

#[test]
fn mosaic_gpu_utils_pure_frontend_contracts() {
    use jax::experimental::mosaic::gpu::utils::{
        debug_scalar_dtype_format, debug_scalar_ty_format, is_contiguous_shape_slice,
    };
    use jax::experimental::mosaic::gpu::{
        Arch, BLACKWELL, DebugScalarType, DynamicSlice, HOPPER, MultimemReductionOp, Partition,
        Partition1D, RUBIN, ThreadSubset, ceil_div, ds, is_memref_transposed, is_signed,
        reduce_shape, tile_shape,
    };

    assert!(ThreadSubset::Warp < ThreadSubset::Warpgroup);
    assert!(ThreadSubset::Warpgroup < ThreadSubset::Block);

    assert_eq!(
        ds(4, 16).unwrap(),
        DynamicSlice {
            base: Some(4),
            length: 16,
        }
    );
    assert_eq!(
        DynamicSlice::dynamic(8).unwrap(),
        DynamicSlice {
            base: None,
            length: 8,
        }
    );
    assert!(
        source_error(ds(-1, 8).unwrap_err())
            .message
            .contains("base must be non-negative")
    );
    assert!(
        source_error(ds(0, -2).unwrap_err())
            .message
            .contains("length must be non-negative")
    );

    let part = Partition::new(
        vec![64, 32],
        vec![Some(0), None],
        Some(vec![4]),
        None,
    )
    .unwrap();
    assert_eq!(part.num_chunks(), &[4]);
    assert_eq!(part.target_block_shape(), vec![16, 32]);
    let by_chunk = Partition::new(
        vec![64, 32],
        vec![Some(0), Some(1)],
        None,
        Some(vec![16, 8]),
    )
    .unwrap();
    assert_eq!(by_chunk.num_chunks(), &[4, 4]);
    assert!(
        source_error(Partition::new(vec![64], vec![Some(0)], None, None).unwrap_err())
            .message
            .contains("Exactly one of num_chunks and chunk_size")
    );
    assert!(
        source_error(Partition::new(vec![65], vec![Some(0)], Some(vec![4]), None).unwrap_err())
            .message
            .contains("Non-divisible partitioning")
    );

    let p1 = Partition1D::new(64, Some(4), None).unwrap();
    assert_eq!(p1.num_chunks(), 4);
    assert_eq!(p1.target_block_shape(), 16);
    let p2 = p1.refine(None, Some(4)).unwrap();
    assert_eq!(p2.num_chunks(), 4);
    assert_eq!(p2.target_block_shape(), 4);

    assert_eq!(tile_shape(&[2, 16, 32], &[8, 16]).unwrap(), vec![2, 2, 2, 8, 16]);
    assert_eq!(tile_shape(&[2, 16], &[]).unwrap(), vec![2, 16]);
    assert!(
        source_error(tile_shape(&[8], &[4, 4]).unwrap_err())
            .message
            .contains("at most rank of shape")
    );
    assert!(
        source_error(tile_shape(&[10, 16], &[4, 4]).unwrap_err())
            .message
            .contains("Non-divisible tiling")
    );

    assert_eq!(reduce_shape(&[2, 3, 4], &[1], false), vec![2, 4]);
    assert_eq!(reduce_shape(&[2, 3, 4], &[1], true), vec![2, 1, 4]);
    assert_eq!(ceil_div(7, 3).unwrap(), 3);

    assert_eq!(is_signed(DType::Bool), Some(false));
    assert_eq!(is_signed(DType::Int32), Some(true));
    assert_eq!(is_signed(DType::Uint16), Some(false));
    assert_eq!(is_signed(DType::Float32), None);

    assert!(HOPPER < BLACKWELL && BLACKWELL < RUBIN);
    assert_eq!(Arch::parse_compute_capability("10.0").unwrap(), BLACKWELL);
    assert!(
        source_error(Arch::parse_compute_capability("gfx942").unwrap_err())
            .message
            .contains("AMD ROCm")
    );

    assert_eq!(MultimemReductionOp::parse("xor").unwrap().as_str(), "xor");
    assert!(MultimemReductionOp::parse("mul").is_err());

    assert_eq!(debug_scalar_ty_format(&DebugScalarType::Index).unwrap(), "%llu");
    assert_eq!(debug_scalar_dtype_format(DType::Float16).unwrap(), "%f");
    assert_eq!(debug_scalar_dtype_format(DType::Float8E8M0Fnu).unwrap(), "%u");
    assert!(
        source_error(debug_scalar_dtype_format(DType::Float64).unwrap_err())
            .message
            .contains("Can't print the type")
    );

    assert!(is_contiguous_shape_slice(&[2, 3, 4], None, 0..3));
    assert!(is_contiguous_shape_slice(&[2, 3, 4], Some(&[12, 4, 1]), 0..3));
    assert!(!is_contiguous_shape_slice(&[2, 3, 4], Some(&[16, 4, 1]), 0..3));
    assert!(!is_memref_transposed(&[12, 4, 1]));
    assert!(is_memref_transposed(&[1, 4, 12]));
}
