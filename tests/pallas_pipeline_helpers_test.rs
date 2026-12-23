//! Port checks for the pure helpers of `jax/_src/pallas/mosaic/pipeline.py`.

use jax::_src::core::{CoreIrError, SourceError};
use jax::_src::pallas::core::{BlockDim, BlockSpec};
use jax::_src::pallas::mosaic::core::{GridDimensionSemantics, MemorySpace, MemorySpaceValue};
use jax::_src::pallas::mosaic::pipeline::{
    BufferCount, BufferType, GridDim, SliceIndex, create_blocked_slice, create_bounded_slice,
    filter_indices, get_block_shape, next_index, or, partition_grid, prev_index, slices_differ,
    to_window_slice, total_buffer_count, tuple_lt, tuples_differ, window_aliases_source,
};

fn source_error(error: CoreIrError) -> SourceError {
    match error {
        CoreIrError::Source(error) => error,
        other => panic!("expected a source error, got {other:?}"),
    }
}

#[test]
fn buffer_counts_follow_the_source_rules() {
    use BufferCount::{Int, Pair};
    use BufferType::{Input, InputOutput, Manual, Output};

    assert_eq!(normalize(Int(3), Input), (3, 0));
    assert_eq!(normalize(Int(3), Output), (0, 3));
    assert_eq!(normalize(Int(3), InputOutput), (3, 1));
    assert_eq!(normalize(Pair((2, 3)), InputOutput), (2, 3));
    assert_eq!(total_buffer_count(2, 3, InputOutput), 4);
    assert_eq!(total_buffer_count(3, 0, Input), 3);

    assert!(BufferType::Manual.manual_deprecation_key().is_some());
    assert!(BufferType::Input.manual_deprecation_key().is_none());
    assert!(source_error(count_error(Int(1), Manual))
        .message()
        .contains("Cannot infer buffer counts for BufferType.MANUAL."));
    assert!(source_error(count_error(Pair((2, 3)), Input))
        .message()
        .contains("buffer_count must be a static int, or a static (in, out) pair of ints for input_output buffers; got (2, 3) for BufferType.INPUT"));
    assert!(source_error(count_error(Int(0), Input))
        .message()
        .contains("buffer_count must be at least 1, got 0"));
}

fn normalize(buffer_count: BufferCount, buffer_type: BufferType) -> (usize, usize) {
    jax::_src::pallas::mosaic::pipeline::normalize_buffer_count(buffer_count, buffer_type)
        .unwrap()
}

fn count_error(buffer_count: BufferCount, buffer_type: BufferType) -> CoreIrError {
    jax::_src::pallas::mosaic::pipeline::normalize_buffer_count(buffer_count, buffer_type)
        .unwrap_err()
}

#[test]
fn block_shape_drops_squeezed_axes() {
    let spec = BlockSpec {
        block_shape: Some(vec![BlockDim::Blocked(4), BlockDim::Squeezed, BlockDim::Blocked(2)]),
        index_map: None,
        memory_space: None,
        pipeline_mode: None,
    };
    assert_eq!(get_block_shape(&spec).unwrap(), vec![4, 2]);
    let spec = BlockSpec {
        block_shape: None,
        index_map: None,
        memory_space: None,
        pipeline_mode: None,
    };
    assert!(source_error(get_block_shape(&spec).unwrap_err())
        .message()
        .contains("Block shape must be specified."));
}

#[test]
fn window_aliases_vmem_and_hbm() {
    let vmem = MemorySpaceValue::Mosaic(MemorySpace::Vmem);
    let hbm = MemorySpaceValue::Mosaic(MemorySpace::Hbm);
    // The default buffer space is VMEM.
    assert!(window_aliases_source(None, &vmem).unwrap());
    assert!(!window_aliases_source(None, &hbm).unwrap());
    assert!(window_aliases_source(Some(&hbm), &vmem).unwrap());
}

#[test]
fn dma_slice_contracts_round_and_preserve_squeezed_axes() {
    assert_eq!(
        create_blocked_slice(1, 8, 16, None).unwrap(),
        jax::_src::pallas::mosaic::pipeline::DynamicSlice { start: 8, size: 8 }
    );
    assert_eq!(
        create_blocked_slice(2, 8, 18, Some(8)).unwrap(),
        jax::_src::pallas::mosaic::pipeline::DynamicSlice { start: 16, size: 8 }
    );
    assert!(source_error(create_blocked_slice(2, 8, 18, None).unwrap_err())
        .message()
        .contains("block_size must divide dim_size"));
    assert_eq!(
        create_bounded_slice(16, 4, 8, 18, Some(8)).unwrap(),
        jax::_src::pallas::mosaic::pipeline::DynamicSlice { start: 16, size: 8 }
    );
    assert_eq!(
        create_bounded_slice(3, 2, 4, 10, None).unwrap(),
        jax::_src::pallas::mosaic::pipeline::DynamicSlice { start: 3, size: 2 }
    );

    let dma = [
        jax::_src::pallas::mosaic::pipeline::DynamicSlice { start: 4, size: 8 },
        jax::_src::pallas::mosaic::pipeline::DynamicSlice { start: 0, size: 1 },
        jax::_src::pallas::mosaic::pipeline::DynamicSlice { start: 8, size: 2 },
    ];
    assert_eq!(
        to_window_slice(&dma, &[BlockDim::Blocked(4), BlockDim::Squeezed, BlockDim::Blocked(2)]),
        vec![
            jax::_src::pallas::mosaic::pipeline::DynamicSlice { start: 0, size: 8 },
            jax::_src::pallas::mosaic::pipeline::DynamicSlice { start: 0, size: 2 },
        ]
    );
}

#[test]
fn dynamic_boolean_and_tuple_helpers() {
    assert_eq!(or(Some(true), None), Some(true));
    assert_eq!(or(Some(false), None), None);
    assert_eq!(or(None, None), None);

    let slice = |start: i64| SliceIndex {
        start: Some(start),
        size: Some(4),
        stride: Some(1),
    };
    assert_eq!(slices_differ(&slice(0), &slice(1)), Some(true));
    assert_eq!(slices_differ(&slice(0), &slice(0)), Some(false));
    assert_eq!(tuples_differ(&[slice(0), slice(1)], &[slice(0), slice(0)]), Some(true));
    assert_eq!(tuple_lt(&[Some(1), Some(2)], &[Some(3), Some(2)]), Some(false));
    assert_eq!(tuple_lt(&[Some(5)], &[Some(3)]), Some(false));
    assert_eq!(tuple_lt(&[None], &[Some(3)]), None);
}

#[test]
fn grid_indices_increment_and_wrap() {
    let grid = [GridDim::Static(2), GridDim::Static(3)];
    let s = GridDim::Static;
    let next = |indices: &[GridDim], allow_overflow: bool| {
        next_index(indices, &grid, allow_overflow)
    };
    assert_eq!(next(&[s(0), s(0)], false), vec![s(0), s(1)]);
    assert_eq!(next(&[s(0), s(2)], false), vec![s(1), s(0)]);
    assert_eq!(next(&[s(1), s(2)], false), vec![s(0), s(0)]);
    assert_eq!(next(&[s(1), s(2)], true), vec![s(2), s(0)]);
    assert_eq!(prev_index(&[s(0), s(0)], &grid), vec![s(1), s(2)]);
    assert_eq!(prev_index(&[s(1), s(2)], &grid), vec![s(1), s(1)]);

    let unit_grid = [GridDim::Static(1), GridDim::Static(3)];
    assert_eq!(
        filter_indices(&[GridDim::Static(7), GridDim::Static(2)], &unit_grid),
        vec![GridDim::Static(0), GridDim::Static(2)]
    );
    assert_eq!(
        next_index(&[GridDim::Static(0), GridDim::Dynamic], &unit_grid, false),
        vec![GridDim::Static(0), GridDim::Dynamic]
    );
}

#[test]
fn partition_grid_splits_divisible_and_uneven_dimensions() {
    use GridDimensionSemantics::{Arbitrary, Parallel};
    let s = GridDim::Static;

    let partitioned = partition_grid(
        &[s(8), s(2)],
        Some(&[Parallel, Arbitrary]),
        Some(s(4)),
        Some(s(2)),
    )
    .unwrap();
    assert_eq!(partitioned.grid, vec![s(2), s(2)]);
    assert_eq!(partitioned.offsets, vec![s(4), s(0)]);

    let partitioned =
        partition_grid(&[s(5)], Some(&[Parallel]), Some(s(2)), Some(s(0))).unwrap();
    assert_eq!(partitioned.grid, vec![s(3)]);
    assert_eq!(partitioned.offsets, vec![s(0)]);
    let partitioned =
        partition_grid(&[s(5)], Some(&[Parallel]), Some(s(2)), Some(s(1))).unwrap();
    assert_eq!(partitioned.grid, vec![s(2)]);
    assert_eq!(partitioned.offsets, vec![s(3)]);

    let partitioned =
        partition_grid(&[GridDim::Dynamic], Some(&[Parallel]), Some(s(2)), Some(s(1))).unwrap();
    assert_eq!(partitioned.grid, vec![GridDim::Dynamic]);
    assert_eq!(partitioned.offsets, vec![GridDim::Dynamic]);

    assert!(source_error(
        partition_grid(&[s(4), s(2)], Some(&[Parallel, Arbitrary]), Some(s(2)), None).unwrap_err()
    )
    .message()
    .contains("Either both num_cores and core_id should be provided, or neither."));
    assert!(source_error(
        partition_grid(&[s(4)], Some(&[Arbitrary]), Some(s(2)), Some(s(0))).unwrap_err()
    )
    .message()
    .contains("Cannot partition over cores without parallel grid dimensions"));
    assert!(source_error(
        partition_grid(
            &[GridDim::Dynamic, GridDim::Dynamic],
            Some(&[Parallel, Parallel]),
            Some(s(2)),
            Some(s(0))
        )
        .unwrap_err()
    )
    .message()
    .contains("Cannot partition over multiple dynamic parallel dimensions"));
}

mod buffered_ref {
    use super::*;
    use jax::_src::pallas::mosaic::pipeline::{BufferedRefBase, DynamicSlice, to_window_slice};

    struct TestRef {
        spec: BlockSpec,
        buffer_type: BufferType,
    }

    impl BufferedRefBase for TestRef {
        fn spec(&self) -> &BlockSpec {
            &self.spec
        }

        fn buffer_type(&self) -> BufferType {
            self.buffer_type
        }
    }

    fn make_ref(buffer_type: BufferType, block_shape: Option<Vec<BlockDim>>) -> TestRef {
        TestRef {
            spec: BlockSpec {
                block_shape,
                index_map: None,
                memory_space: None,
                pipeline_mode: None,
            },
            buffer_type,
        }
    }

    #[test]
    fn buffer_type_predicates_and_defaults() {
        let input = make_ref(BufferType::Input, None);
        assert!(input.is_input());
        assert!(!input.is_output());
        assert!(!input.is_input_output());
        assert!(!input.is_manual());
        assert_eq!(input.in_buffer_count(), 0);
        assert_eq!(input.out_buffer_count(), 0);
        assert!(!input.is_buffered());
        assert!(!input.is_trivial_windowing());
        assert_eq!(input.prefetched_count(), 0);
        assert!(!input.await_prefetch());
        assert!(input.compute_index().is_none());
        assert!(std::ptr::eq(input.bind_existing_ref(), &input));

        let both = make_ref(BufferType::InputOutput, None);
        assert!(both.is_input() && both.is_output() && both.is_input_output());
        let manual = make_ref(BufferType::Manual, None);
        assert!(manual.is_manual());
        assert!(!manual.is_input() && !manual.is_output());
    }

    #[test]
    fn indirect_block_dims_and_window_slices() {
        let direct = make_ref(BufferType::Input, Some(vec![BlockDim::Blocked(4)]));
        assert!(!direct.has_indirect());
        let indirect = make_ref(
            BufferType::Input,
            Some(vec![BlockDim::Blocked(4), BlockDim::Indirect(8)]),
        );
        assert!(indirect.has_indirect());
        assert!(!indirect.is_trivial_windowing());

        let dma_slice = [
            DynamicSlice { start: 8, size: 4 },
            DynamicSlice { start: 0, size: 1 },
            DynamicSlice { start: 16, size: 8 },
        ];
        let block_shape = [
            BlockDim::Blocked(4),
            BlockDim::Squeezed,
            BlockDim::Blocked(8),
        ];
        let window = to_window_slice(&dma_slice, &block_shape);
        assert_eq!(
            window,
            vec![
                DynamicSlice { start: 0, size: 4 },
                DynamicSlice { start: 0, size: 8 },
            ]
        );
    }
}

mod buffered_ref_plan {
    use super::*;
    use jax::_src::pallas::core::MemorySpace as PallasMemorySpace;
    use jax::_src::pallas::mosaic::pipeline::{
        BufferedRef, BufferedRefPlan, plan_buffered_ref,
    };
    use jax::_src::tpu_info::Tiling;

    fn spec(block_shape: Option<Vec<BlockDim>>, memory_space: Option<PallasMemorySpace>) -> BlockSpec {
        BlockSpec {
            block_shape,
            index_map: None,
            memory_space,
            pipeline_mode: None,
        }
    }

    #[test]
    fn plans_alias_and_allocate_windows() {
        let aliased = plan_buffered_ref(
            &spec(Some(vec![BlockDim::Blocked(16)]), Some(PallasMemorySpace::Default)),
            &[64],
            BufferType::Input,
            BufferCount::Int(2),
            None,
            false,
            &MemorySpaceValue::Mosaic(MemorySpace::Vmem),
            None,
            false,
            0,
        )
        .unwrap();
        assert!(aliased.aliases_source);
        assert_eq!(aliased.in_buffer_count, 0);
        assert_eq!(aliased.window_shape, None);

        let allocated = plan_buffered_ref(
            &spec(Some(vec![BlockDim::Blocked(16)]), Some(PallasMemorySpace::Default)),
            &[64],
            BufferType::Input,
            BufferCount::Int(2),
            None,
            false,
            &MemorySpaceValue::None,
            None,
            false,
            0,
        )
        .unwrap();
        assert!(!allocated.aliases_source);
        assert_eq!(allocated.window_shape, Some(vec![32]));
        assert!(allocated.needs_input_semaphores);
        assert!(!allocated.needs_output_semaphores);

        let in_out = plan_buffered_ref(
            &spec(Some(vec![BlockDim::Blocked(4), BlockDim::Blocked(8)]), Some(PallasMemorySpace::Default)),
            &[64, 64],
            BufferType::InputOutput,
            BufferCount::Pair((2, 1)),
            None,
            false,
            &MemorySpaceValue::None,
            None,
            false,
            0,
        )
        .unwrap();
        assert_eq!(in_out.window_shape, Some(vec![2, 4, 8]));
        assert!(in_out.needs_input_semaphores && in_out.needs_output_semaphores);

        let sparse = plan_buffered_ref(
            &spec(Some(vec![BlockDim::Blocked(8)]), Some(PallasMemorySpace::Default)),
            &[64],
            BufferType::Input,
            BufferCount::Int(2),
            None,
            false,
            &MemorySpaceValue::None,
            Some(Tiling::SparseCore),
            false,
            0,
        )
        .unwrap();
        assert_eq!(sparse.window_shape, Some(vec![2, 8]));

        let trivial = plan_buffered_ref(
            &spec(Some(vec![BlockDim::Blocked(4), BlockDim::Blocked(8)]), Some(PallasMemorySpace::Default)),
            &[4, 8],
            BufferType::InputOutput,
            BufferCount::Pair((2, 2)),
            None,
            false,
            &MemorySpaceValue::None,
            None,
            true,
            0,
        )
        .unwrap();
        assert_eq!(trivial.window_shape, Some(vec![4, 8]));
        assert!(!trivial.needs_input_semaphores);
        assert!(!trivial.needs_output_semaphores);
    }

    #[test]
    fn plan_validations_match_the_source() {
        let any_space = spec(Some(vec![BlockDim::Blocked(4)]), Some(PallasMemorySpace::Any));
        assert!(source_error(
            plan_buffered_ref(
                &any_space,
                &[8],
                BufferType::Input,
                BufferCount::Int(2),
                None,
                false,
                &MemorySpaceValue::None,
                None,
                false,
                0,
            )
            .unwrap_err()
        )
        .message()
        .contains("Unsupported buffer memory space:"));

        let vmem = spec(Some(vec![BlockDim::Blocked(4)]), Some(PallasMemorySpace::Default));
        assert!(source_error(
            plan_buffered_ref(
                &vmem,
                &[8],
                BufferType::Input,
                BufferCount::Int(1),
                Some(1),
                true,
                &MemorySpaceValue::None,
                None,
                false,
                0,
            )
            .unwrap_err()
        )
        .message()
        .contains("use_lookahead=True requires input buffer_count >= 2, got buffer_count=1 for BufferType.INPUT."));
        assert!(source_error(
            plan_buffered_ref(
                &vmem,
                &[8],
                BufferType::Input,
                BufferCount::Int(2),
                None,
                true,
                &MemorySpaceValue::None,
                None,
                false,
                0,
            )
            .unwrap_err()
        )
        .message()
        .contains("grid_rank must be specified when use_lookahead is True."));
        assert!(source_error(
            plan_buffered_ref(
                &vmem,
                &[8],
                BufferType::Input,
                BufferCount::Int(2),
                None,
                false,
                &MemorySpaceValue::None,
                None,
                false,
                3,
            )
            .unwrap_err()
        )
        .message()
        .contains("prefetched_count must be at most in_buffer_count for non-trivial windowing, got prefetched_count=3 and in_buffer_count=2"));

    }

    #[test]
    fn buffered_ref_slots_wrap_statically() {
        let plan = BufferedRefPlan {
            aliases_source: false,
            in_buffer_count: 2,
            out_buffer_count: 0,
            grid_rank: Some(2),
            window_shape: Some(vec![32]),
            needs_input_semaphores: true,
            needs_output_semaphores: false,
            tiling: None,
            is_trivial_windowing: false,
            prefetched_count: 0,
        };
        let reference = BufferedRef::from_plan(
            plan,
            spec(Some(vec![BlockDim::Blocked(16)]), Some(PallasMemorySpace::Default)),
            BufferType::Input,
        );
        assert!(reference.use_lookahead());
        assert_eq!(reference.buffer_count().unwrap(), 2);
        assert!(reference.has_allocated_buffer);
        let reference = reference
            .with_slot_index(
                Some(GridDim::Static(3)),
                None,
                Some(GridDim::Dynamic),
                None,
            )
            .with_next_fetch(Some(vec![GridDim::Static(1)]));
        assert_eq!(reference.current_copy_in_slot(), GridDim::Static(1));
        assert_eq!(reference.current_wait_in_slot(), GridDim::Dynamic);
        assert_eq!(reference.next_fetch, Some(vec![GridDim::Static(1)]));

        let unbuffered = BufferedRef::from_plan(
            BufferedRefPlan {
                aliases_source: true,
                in_buffer_count: 0,
                out_buffer_count: 0,
                grid_rank: None,
                window_shape: None,
                needs_input_semaphores: false,
                needs_output_semaphores: false,
                tiling: None,
                is_trivial_windowing: false,
                prefetched_count: 0,
            },
            spec(None, None),
            BufferType::Input,
        );
        assert!(!unbuffered.use_lookahead());
        assert!(source_error(unbuffered.buffer_count().unwrap_err())
            .message()
            .contains("buffer count is undefined"));
    }
}

mod buffered_ref_lifecycle {
    use super::*;
    use jax::_src::pallas::core::MemorySpace as PallasMemorySpace;
    use jax::_src::pallas::mosaic::pipeline::{
        BufferedRef, BufferedRefPlan, plan_buffered_ref,
    };

    fn input_plan(prefetched_count: usize, grid_rank: Option<usize>) -> BufferedRefPlan {
        BufferedRefPlan {
            aliases_source: false,
            in_buffer_count: 2,
            out_buffer_count: 0,
            grid_rank,
            window_shape: Some(vec![32]),
            needs_input_semaphores: true,
            needs_output_semaphores: false,
            tiling: None,
            is_trivial_windowing: false,
            prefetched_count,
        }
    }

    fn vmem_spec() -> BlockSpec {
        BlockSpec {
            block_shape: Some(vec![BlockDim::Blocked(16)]),
            index_map: None,
            memory_space: Some(PallasMemorySpace::Default),
            pipeline_mode: None,
        }
    }

    #[test]
    fn initialize_slots_sets_each_direction() {
        let input = BufferedRef::from_plan(input_plan(0, Some(2)), vmem_spec(), BufferType::Input)
            .initialize_slots()
            .unwrap();
        assert_eq!(input.copy_in_slot, Some(GridDim::Static(0)));
        assert_eq!(input.wait_in_slot, Some(GridDim::Static(0)));
        assert_eq!(input.copy_out_slot, None);
        assert_eq!(input.wait_out_slot, None);
        assert_eq!(
            input.next_fetch,
            Some(vec![GridDim::Static(0), GridDim::Static(0)])
        );

        let output = BufferedRef::from_plan(
            BufferedRefPlan {
                in_buffer_count: 0,
                out_buffer_count: 1,
                needs_input_semaphores: false,
                needs_output_semaphores: true,
                ..input_plan(0, None)
            },
            vmem_spec(),
            BufferType::Output,
        )
        .initialize_slots()
        .unwrap();
        assert_eq!(output.copy_in_slot, None);
        assert_eq!(output.wait_in_slot, None);
        assert_eq!(output.copy_out_slot, Some(GridDim::Static(0)));
        assert_eq!(output.wait_out_slot, Some(GridDim::Static(0)));
        assert_eq!(output.next_fetch, None);

        let prefetched =
            BufferedRef::from_plan(input_plan(2, None), vmem_spec(), BufferType::Input);
        assert!(source_error(prefetched.initialize_slots().unwrap_err())
            .message()
            .contains("Expected external window buffer to be bound for prefetched input (prefetched_count=2), but window_ref is None."));
        let alias_plan = BufferedRefPlan {
            aliases_source: true,
            in_buffer_count: 0,
            out_buffer_count: 0,
            grid_rank: None,
            window_shape: None,
            needs_input_semaphores: false,
            needs_output_semaphores: false,
            tiling: None,
            is_trivial_windowing: false,
            prefetched_count: 2,
        };
        let bound = BufferedRef::from_plan(alias_plan.clone(), vmem_spec(), BufferType::Input)
            .bind_existing_ref()
            .initialize_slots()
            .unwrap();
        assert!(bound.window_bound);
        assert!(!BufferedRef::from_plan(alias_plan, vmem_spec(), BufferType::Input)
            .bind_existing_ref()
            .unbind_refs()
            .window_bound);
    }

    #[test]
    fn advances_respect_direction_and_predicates() {
        let input = BufferedRef::from_plan(input_plan(0, Some(2)), vmem_spec(), BufferType::Input)
            .initialize_slots()
            .unwrap();
        let advanced = input.clone().advance_copy_in_slot(Some(true));
        assert_eq!(advanced.copy_in_slot, Some(GridDim::Static(1)));
        let held = advanced.clone().advance_copy_in_slot(Some(false));
        assert_eq!(held.copy_in_slot, Some(GridDim::Static(1)));
        let dynamic = held.advance_copy_in_slot(None);
        assert_eq!(dynamic.copy_in_slot, Some(GridDim::Dynamic));
        // Input refs never advance output slots.
        assert_eq!(
            dynamic.clone().advance_copy_out_slot(Some(true)).copy_out_slot,
            None
        );

        let fetched = input
            .advance_next_fetch(&[GridDim::Static(3), GridDim::Static(3)])
            .unwrap();
        assert_eq!(
            fetched.next_fetch_indices().unwrap(),
            &[GridDim::Static(0), GridDim::Static(1)]
        );
        let no_fetch = BufferedRef::from_plan(input_plan(0, None), vmem_spec(), BufferType::Input);
        assert!(source_error(no_fetch.clone().next_fetch_indices().unwrap_err())
            .message()
            .contains("Can only get fetch indices if using lookahead."));
        assert!(source_error(no_fetch.advance_next_fetch(&[GridDim::Static(0)]).unwrap_err())
            .message()
            .contains("next_fetch is None"));
    }

    #[test]
    fn plan_matches_create_for_a_buffered_input() {
        let plan = plan_buffered_ref(
            &vmem_spec(),
            &[64],
            BufferType::Input,
            BufferCount::Int(2),
            None,
            false,
            &MemorySpaceValue::None,
            None,
            false,
            0,
        )
        .unwrap();
        assert_eq!(plan.window_shape, Some(vec![32]));
        assert_eq!(
            jax::_src::pallas::mosaic::pipeline::total_buffer_count(
                plan.in_buffer_count,
                plan.out_buffer_count,
                BufferType::Input
            ),
            2
        );
    }
}

mod scheduler {
    use super::*;
    use jax::_src::pallas::mosaic::pipeline::Scheduler;

    fn ref_with(in_buffer_count: usize, _indirect: bool, trivial: bool) -> jax::_src::pallas::mosaic::pipeline::BufferedRefPlan {
        jax::_src::pallas::mosaic::pipeline::BufferedRefPlan {
            aliases_source: false,
            in_buffer_count,
            out_buffer_count: 0,
            grid_rank: None,
            window_shape: Some(vec![8]),
            needs_input_semaphores: true,
            needs_output_semaphores: false,
            tiling: None,
            is_trivial_windowing: trivial,
            prefetched_count: 0,
        }
    }

    fn make_ref(plan: jax::_src::pallas::mosaic::pipeline::BufferedRefPlan, block_shape: Option<Vec<BlockDim>>) -> jax::_src::pallas::mosaic::pipeline::BufferedRef {
        jax::_src::pallas::mosaic::pipeline::BufferedRef::from_plan(
            plan,
            BlockSpec {
                block_shape,
                index_map: None,
                memory_space: None,
                pipeline_mode: None,
            },
            BufferType::Input,
        )
    }

    #[test]
    fn scheduler_precomputes_step_indices() {
        let scheduler = Scheduler::new(
            GridDim::Static(1),
            &[GridDim::Static(1), GridDim::Static(2)],
            &[GridDim::Static(2), GridDim::Static(3)],
            &[GridDim::Static(0), GridDim::Static(0)],
            2,
            true,
            false,
        );
        assert_eq!(scheduler.num_steps, GridDim::Static(6));
        assert_eq!(scheduler.first_step, Some(false));
        assert_eq!(scheduler.last_step, Some(false));
        assert_eq!(scheduler.indices, vec![GridDim::Static(1), GridDim::Static(2)]);
        assert_eq!(scheduler.next_indices, vec![GridDim::Static(0), GridDim::Static(0)]);
        assert_eq!(
            scheduler.fetch_indices,
            vec![
                vec![GridDim::Static(1), GridDim::Static(2)],
                vec![GridDim::Static(0), GridDim::Static(0)],
                vec![GridDim::Static(0), GridDim::Static(1)],
            ]
        );
        assert_eq!(
            scheduler.prev_indices,
            vec![
                vec![GridDim::Static(1), GridDim::Static(2)],
                vec![GridDim::Static(1), GridDim::Static(1)],
            ]
        );

        // Offsets are applied to every index list.
        let offset = Scheduler::new(
            GridDim::Static(0),
            &[GridDim::Static(1), GridDim::Static(2)],
            &[GridDim::Static(2), GridDim::Static(3)],
            &[GridDim::Static(10), GridDim::Static(20)],
            2,
            true,
            false,
        );
        assert_eq!(offset.first_step, Some(true));
        assert_eq!(offset.indices, vec![GridDim::Static(11), GridDim::Static(22)]);
        assert_eq!(offset.next_indices, vec![GridDim::Static(10), GridDim::Static(20)]);
        assert_eq!(
            offset.prev_indices[1],
            vec![GridDim::Static(11), GridDim::Static(21)]
        );

        // Dynamic steps make the step predicates unknown.
        let dynamic = Scheduler::new(
            GridDim::Dynamic,
            &[GridDim::Static(0), GridDim::Static(0)],
            &[GridDim::Static(2), GridDim::Static(3)],
            &[GridDim::Static(0), GridDim::Static(0)],
            1,
            false,
            true,
        );
        assert_eq!(dynamic.first_step, None);
        assert_eq!(dynamic.last_step, None);
        assert_eq!(dynamic.num_steps, GridDim::Static(6));
        assert_eq!(dynamic.fetch_indices.len(), 2);
        assert_eq!(dynamic.prev_indices.len(), 1);
    }

    #[test]
    fn scheduler_fetch_and_change_guards() {
        let scheduler = Scheduler::new(
            GridDim::Static(5),
            &[GridDim::Static(0), GridDim::Static(0)],
            &[GridDim::Static(2), GridDim::Static(3)],
            &[GridDim::Static(0), GridDim::Static(0)],
            1,
            true,
            false,
        );
        let buffered = make_ref(ref_with(2, false, false), Some(vec![BlockDim::Blocked(4)]));
        assert_eq!(scheduler.out_of_fetch(&buffered), Some(true));
        let early = Scheduler::new(
            GridDim::Static(4),
            &[GridDim::Static(0), GridDim::Static(0)],
            &[GridDim::Static(2), GridDim::Static(3)],
            &[GridDim::Static(0), GridDim::Static(0)],
            1,
            true,
            false,
        );
        assert_eq!(early.out_of_fetch(&buffered), Some(false));
        let unbuffered = make_ref(ref_with(0, false, false), None);
        assert_eq!(scheduler.out_of_fetch(&unbuffered), Some(false));

        let indirect = make_ref(
            ref_with(2, true, false),
            Some(vec![BlockDim::Blocked(4), BlockDim::Indirect(8)]),
        );
        assert_eq!(scheduler.has_changed(&indirect, 1).unwrap(), Some(true));
        assert_eq!(scheduler.will_change_current(&indirect).unwrap(), Some(true));
        assert_eq!(scheduler.will_change_fetch(&indirect).unwrap(), Some(true));

        let trivial = make_ref(ref_with(2, false, true), Some(vec![BlockDim::Blocked(4)]));
        assert_eq!(scheduler.has_changed(&trivial, 1).unwrap(), Some(false));
        assert_eq!(scheduler.will_change_current(&trivial).unwrap(), Some(false));

        // Plain buffered refs require the index map, which is a provider gap.
        assert!(matches!(
            scheduler.will_change_current(&buffered).unwrap_err(),
            jax::_src::core::CoreIrError::UnsupportedProvider { .. }
        ));
        assert!(scheduler.has_changed(&buffered, 0).is_err());
    }
}

mod allocation_planning {
    use super::*;
    use jax::_src::core::{
        AbstractValueRef, Atom, CoreIrValue, Effects, Jaxpr, JaxprConstructionRuntime,
        JaxprEqnContext, JaxprEqnContextProvider, JaxprParams, ShapedArray, Var, new_jaxpr_eqn,
        primitive, primitive_ref,
    };
    use jax::_src::dtypes::DType;
    use jax::_src::pallas::core::{
        BufferCount as CoreBufferCount, Buffered, GridMapIndex, RevisitMode,
    };
    use jax::_src::pallas::mosaic::pipeline::{
        PipelineRefSpec, jaxpr_has_primitive, plan_pipeline_allocations,
        spec_has_trivial_windowing, zip_grid,
    };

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

    fn spec_with(
        block_shape: Option<Vec<BlockDim>>,
        mode: Option<Buffered>,
    ) -> BlockSpec {
        BlockSpec {
            block_shape,
            index_map: None,
            memory_space: None,
            pipeline_mode: mode,
        }
    }

    fn ref_spec<'a>(spec: Option<BlockSpec>, shape: &'a [usize]) -> PipelineRefSpec<'a> {
        PipelineRefSpec {
            spec,
            value_shape: shape,
            memory_space: MemorySpaceValue::None,
        }
    }

    #[test]
    fn trivial_windowing_detection() {
        assert!(spec_has_trivial_windowing(None, &[], &[4]).unwrap());
        assert!(spec_has_trivial_windowing(Some(&spec_with(None, None)), &[], &[4]).unwrap());
        assert!(spec_has_trivial_windowing(
            Some(&spec_with(Some(vec![BlockDim::Blocked(4)]), None)),
            &[],
            &[4]
        )
        .unwrap());
        assert!(!spec_has_trivial_windowing(
            Some(&spec_with(Some(vec![BlockDim::Blocked(2)]), None)),
            &[],
            &[4]
        )
        .unwrap());
        assert!(!spec_has_trivial_windowing(
            Some(&spec_with(Some(vec![BlockDim::BoundedSlice(4)]), None)),
            &[],
            &[4]
        )
        .unwrap());

        // An index map with a nontrivial grid needs tracing.
        let mut spec = spec_with(Some(vec![BlockDim::Blocked(4)]), None);
        spec.index_map = Some(jax::_src::pallas::core::IndexMapFunc::new(
            |indices| Ok(indices.iter().map(|_| GridMapIndex::Index(0)).collect()),
        ));
        assert!(spec_has_trivial_windowing(Some(&spec), &[GridDim::Static(1)], &[4]).unwrap());
        assert!(matches!(
            spec_has_trivial_windowing(Some(&spec), &[GridDim::Static(2)], &[4]).unwrap_err(),
            CoreIrError::UnsupportedProvider { .. }
        ));
    }

    #[test]
    fn zip_grid_fills_dynamic_dims() {
        assert_eq!(
            zip_grid(
                &[GridDim::Static(7), GridDim::Static(9)],
                &[GridDim::Static(1), GridDim::Dynamic, GridDim::Static(3)]
            ),
            vec![GridDim::Static(1), GridDim::Static(7), GridDim::Static(3)]
        );
    }

    #[test]
    fn jaxpr_primitive_search_includes_nested_jaxprs() {
        let roll_prim = primitive("roll");
        let map_prim = primitive("map");
        let inner = add_test_jaxpr(&primitive_ref(&roll_prim));
        let outer =
            add_test_jaxpr_with_subjaxpr(&primitive_ref(&map_prim), inner.clone());
        let roll = primitive_ref(&roll_prim);
        let map = primitive_ref(&map_prim);
        assert!(jaxpr_has_primitive(&inner, &roll));
        assert!(!jaxpr_has_primitive(&inner, &map));
        assert!(jaxpr_has_primitive(&outer, &map));
        assert!(jaxpr_has_primitive(&outer, &roll));
    }

    #[test]
    fn pipeline_allocations_follow_buffering_rules() {
        let inputs = [ref_spec(
            Some(spec_with(Some(vec![BlockDim::Blocked(4)]), None)),
            &[4],
        )];
        let outputs = [ref_spec(
            Some(spec_with(Some(vec![BlockDim::Blocked(4)]), None)),
            &[4],
        )];
        let plans = plan_pipeline_allocations(
            &inputs,
            &outputs,
            Some(&[GridDim::Static(2)]),
            None,
        )
        .unwrap();
        // Trivial inputs/outputs without explicit buffering use one slot.
        assert_eq!(plans.inputs[0].in_buffer_count, 1);
        assert_eq!(plans.outputs[0].out_buffer_count, 1);
        assert_eq!(plans.into_vec().len(), 2);

        // Non-trivial blocks default to two input slots.
        let nontrivial = [ref_spec(
            Some(spec_with(Some(vec![BlockDim::Blocked(2)]), None)),
            &[8],
        )];
        let plans = plan_pipeline_allocations(
            &nontrivial,
            &[],
            Some(&[GridDim::Static(2)]),
            None,
        )
        .unwrap();
        assert_eq!(plans.inputs[0].in_buffer_count, 2);

        // Explicit buffering controls lookahead; lookahead needs a grid.
        let lookahead_spec = spec_with(
            Some(vec![BlockDim::Blocked(2)]),
            Some(Buffered {
                buffer_count: CoreBufferCount::Single(2),
                use_lookahead: true,
                revisit: None,
                prefetched_count: 0,
            }),
        );
        let lookahead = [ref_spec(Some(lookahead_spec), &[8])];
        assert!(source_error(
            plan_pipeline_allocations(&lookahead, &[], None, None).unwrap_err()
        )
        .message()
        .contains("Grid must be specified when using lookahead."));
        let plans = plan_pipeline_allocations(
            &lookahead,
            &[],
            Some(&[GridDim::Static(2)]),
            None,
        )
        .unwrap();
        assert_eq!(plans.inputs[0].grid_rank, Some(1));

        // Output buffering rejects lookahead and RevisitMode.
        let output_lookahead = [ref_spec(
            Some(spec_with(
                Some(vec![BlockDim::Blocked(2)]),
                Some(Buffered {
                    buffer_count: CoreBufferCount::Single(2),
                    use_lookahead: true,
                    revisit: None,
                    prefetched_count: 0,
                }),
            )),
            &[8],
        )];
        assert!(source_error(
            plan_pipeline_allocations(&[], &output_lookahead, Some(&[GridDim::Static(2)]), None)
                .unwrap_err()
        )
        .message()
        .contains("Output buffering does not support lookahead."));
        let output_revisit = [ref_spec(
            Some(spec_with(
                Some(vec![BlockDim::Blocked(2)]),
                Some(Buffered {
                    buffer_count: CoreBufferCount::Single(2),
                    use_lookahead: false,
                    revisit: Some(RevisitMode::Any),
                    prefetched_count: 0,
                }),
            )),
            &[8],
        )];
        assert!(source_error(
            plan_pipeline_allocations(&[], &output_revisit, Some(&[GridDim::Static(2)]), None)
                .unwrap_err()
        )
        .message()
        .contains("emit_pipeline does not implement RevisitMode."));
    }

    fn add_test_jaxpr(prim: &jax::_src::core::PrimitiveRef) -> Jaxpr {
        let aval = AbstractValueRef::new(ShapedArray::new(
            vec![num_bigint::BigInt::from(4)],
            DType::Float32,
            false,
        ));
        let x = Var::new(aval.clone());
        let out = Var::new(aval);
        let eqn = new_jaxpr_eqn(
            vec![Atom::Var(x.clone())],
            vec![out.clone()],
            prim.clone(),
            JaxprParams::default(),
            Effects::new(),
            Some(jax::_src::source_info_util::new_source_info()),
            JaxprEqnContext::new(&Ctx).unwrap(),
        );
        Jaxpr::new_normal(
            &Ctx,
            Vec::new(),
            vec![x],
            vec![Atom::Var(out)],
            vec![eqn],
            Effects::new(),
            None,
            false,
            None,
        )
        .unwrap()
    }

    fn add_test_jaxpr_with_subjaxpr(
        prim: &jax::_src::core::PrimitiveRef,
        inner: Jaxpr,
    ) -> Jaxpr {
        let aval = AbstractValueRef::new(ShapedArray::new(
            vec![num_bigint::BigInt::from(4)],
            DType::Float32,
            false,
        ));
        let x = Var::new(aval.clone());
        let out = Var::new(aval);
        let mut params = std::collections::BTreeMap::new();
        params.insert("jaxpr".to_owned(), std::sync::Arc::new(inner) as CoreIrValue);
        let eqn = new_jaxpr_eqn(
            vec![Atom::Var(x.clone())],
            vec![out.clone()],
            prim.clone(),
            params,
            Effects::new(),
            Some(jax::_src::source_info_util::new_source_info()),
            JaxprEqnContext::new(&Ctx).unwrap(),
        );
        Jaxpr::new_normal(
            &Ctx,
            Vec::new(),
            vec![x],
            vec![Atom::Var(out)],
            vec![eqn],
            Effects::new(),
            None,
            false,
            None,
        )
        .unwrap()
    }
}
