//! Port checks for `jax/_src/pallas/core.py` (data model, block dims, grid
//! tracing environment, lowering-rule registry, cost estimate).

use jax::_src::core::{
    AbstractValueRef, CoreIrError, ShapedArray, SourceError, SourceErrorClass,
};
use jax::_src::dtypes::DType;
use jax::_src::pallas::core::{
    self, BlockDim, BlockDimOrInt, BlockSpec, BufferCount, Buffered, CoreMemorySpace, CostEstimate,
    GridAxis, GridMappingDim, MemorySpace, Mesh, NoBlockSpec, RevisitMode, ScratchShape,
    SEMAPHORE_INTERPRET_DTYPE, SEMAPHORE_MAX_VALUE, axis_frame, block_shape, current_grid_env,
    debug_check, debug_checks_enabled, get_lowering_rule, grid_env, ref_block_shape,
    register_lowering_rule, set_debug_checks, NO_BLOCK_SPEC,
};
use num_bigint::BigInt;

fn source_error(error: CoreIrError) -> SourceError {
    match error {
        CoreIrError::Source(error) => error,
        other => panic!("expected a source error, got {other:?}"),
    }
}

fn shaped(shape: &[usize], dtype: DType) -> AbstractValueRef {
    AbstractValueRef::new(ShapedArray::new(
        shape.iter().map(|&dim| BigInt::from(dim)).collect(),
        dtype,
        false,
    ))
}

#[derive(Debug)]
struct TestMesh {
    spaces: Vec<MemorySpace>,
}

impl Mesh for TestMesh {
    fn default_memory_space(&self) -> MemorySpace {
        MemorySpace::Default
    }
    fn shape(&self) -> Vec<(String, usize)> {
        vec![("x".to_owned(), 4)]
    }
    fn core_type_name(&self) -> &str {
        "TestCore"
    }
    fn discharges_effect(&self, _effect: &jax::_src::effects::EffectValue) -> bool {
        false
    }
    fn supported_memory_spaces(&self) -> Vec<MemorySpace> {
        self.spaces.clone()
    }
}

#[test]
fn buffered_validates_lookahead_and_revisit_mode() {
    let buffered = Buffered::with_count(BufferCount::Single(2)).unwrap();
    assert_eq!(buffered.buffer_count, BufferCount::Single(2));
    assert!(buffered.revisit.is_none());

    let error = Buffered::new(BufferCount::Single(1), true, None, 0).unwrap_err();
    assert!(source_error(error)
        .message()
        .contains("use_lookahead=True requires input buffer_count >= 2"));
    let error = Buffered::new(BufferCount::Pair(1, 3), true, None, 0).unwrap_err();
    assert!(source_error(error).message().contains("got buffer_count=(1,3)"));
    assert!(Buffered::new(BufferCount::Pair(2, 3), true, Some(RevisitMode::Any), 1).is_ok());
    assert_eq!(RevisitMode::Immediate.as_str(), "immediate");
    assert_eq!(RevisitMode::Any.as_str(), "any");
}

#[test]
fn memory_spaces_and_refs_map_to_core_avals() {
    assert_eq!(MemorySpace::Any.value(), "any");
    assert_eq!(MemorySpace::Default.value(), "default");
    assert_eq!(MemorySpace::Error.memory_kind(), "device");

    let reference = MemorySpace::Default.array(&[4, 8], DType::Float32);
    assert_eq!(reference.shape().unwrap(), vec![BigInt::from(4), BigInt::from(8)]);
    assert_eq!(reference.dtype().unwrap(), DType::Float32);
    let aval = reference.get_array_aval().unwrap();
    let comparison = aval.comparison().expect("shaped array");
    assert_eq!(comparison.memory_space, jax::_src::core::MemorySpace::Device);

    let any = MemorySpace::Any.from_type(shaped(&[2], DType::Int32));
    let aval = any.get_array_aval().unwrap();
    assert_eq!(
        aval.comparison().unwrap().memory_space,
        jax::_src::core::MemorySpace::Any
    );
    let reference_aval = any.get_ref_aval().unwrap();
    assert_eq!(
        reference_aval.memory_space(),
        Some(jax::_src::core::MemorySpace::Any)
    );

    // Equality is structural on the aval and exact on the memory space.
    let left = MemorySpace::Default.array(&[2], DType::Float32);
    let right = MemorySpace::Default.array(&[2], DType::Float32);
    assert_eq!(left, right);
    assert_ne!(left, MemorySpace::Any.array(&[2], DType::Float32));
}

#[test]
fn core_memory_space_checks_mesh_support() {
    let mesh = TestMesh {
        spaces: vec![MemorySpace::Default],
    };
    let space = CoreMemorySpace::new(MemorySpace::Default, mesh).unwrap();
    assert_eq!(space.name(), "default@TestCore");
    assert_eq!(space.memory_kind(), "device");
    assert_eq!(space.array(&[3], DType::Float32).shape().unwrap(), vec![BigInt::from(3)]);

    let mesh = TestMesh {
        spaces: vec![MemorySpace::Default],
    };
    let error = CoreMemorySpace::new(MemorySpace::Key, mesh).unwrap_err();
    assert!(source_error(error)
        .message()
        .contains("Memory space key is not supported by mesh TestCore"));
}

#[test]
fn grid_context_and_grid_env_track_nesting() {
    let context = core::PallasGridContext {
        grid: vec![
            GridMappingDim::Static(4),
            GridMappingDim::Dynamic(core::DYNAMIC_GRID_DIM),
        ],
        mapped_dims: vec![0],
    };
    assert_eq!(context.size(0).unwrap(), GridMappingDim::Static(4));
    assert_eq!(
        context.size(1).unwrap(),
        GridMappingDim::Dynamic(core::DYNAMIC_GRID_DIM)
    );
    let error = context.size(2).unwrap_err();
    assert!(source_error(error)
        .message()
        .contains("Axis 2 is out of bounds for grid (4, DynamicGridDim)"));

    // `axis_frame` asserts when no context is active.
    let error = axis_frame().unwrap_err();
    assert_eq!(source_error(error).class(), SourceErrorClass::AssertionError);

    core::with_grid_context(context, || {
        assert!(axis_frame().is_ok());
        assert!(current_grid_env().is_none());
        grid_env(vec![GridAxis::concrete(1, 4)], || {
            let env = current_grid_env().expect("grid env");
            assert_eq!(env.len(), 1);
            assert_eq!(env[0].size(), 4);
        });
        assert!(current_grid_env().is_none());
    });
    assert!(axis_frame().is_err());
}

#[test]
fn grid_context_and_grid_env_restore_after_unwind() {
    let context = core::PallasGridContext {
        grid: vec![GridMappingDim::Static(2)],
        mapped_dims: Vec::new(),
    };
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        core::with_grid_context(context, || {
            grid_env(vec![GridAxis::concrete(0, 2)], || panic!("stop"));
        });
    }));
    assert!(result.is_err());
    assert!(axis_frame().is_err());
    assert!(current_grid_env().is_none());
}

#[test]
fn lowering_rule_registry_checks_the_platform() {
    struct Params;
    register_lowering_rule::<Params>("rule", "tpu");
    let rule = get_lowering_rule::<Params>("tpu").unwrap().expect("registered");
    assert_eq!(rule.downcast_ref::<&str>(), Some(&"rule"));

    let error = get_lowering_rule::<Params>("gpu").unwrap_err();
    assert!(source_error(error)
        .message()
        .contains("Compiler params for platform tpu cannot be used for gpu lowering."));

    struct Unregistered;
    assert!(get_lowering_rule::<Unregistered>("tpu").unwrap().is_none());
}

#[test]
fn debug_flags_gate_the_check() {
    set_debug_checks(false);
    assert!(!debug_checks_enabled());
    assert!(debug_check(false, "unreachable").is_ok());

    set_debug_checks(true);
    assert!(debug_checks_enabled());
    assert!(debug_check(true, "ok").is_ok());
    let error = debug_check(false, "boom").unwrap_err();
    assert_eq!(
        source_error(error).class(),
        SourceErrorClass::NotImplementedError
    );
    assert!(source_error(debug_check(false, "boom").unwrap_err())
        .message()
        .contains("boom"));
    set_debug_checks(false);
}

#[test]
fn cost_estimate_serializes_like_the_source() {
    let estimate = CostEstimate {
        flops: 10,
        transcendentals: 2,
        bytes_accessed: 64,
        remote_bytes_transferred: 0,
    };
    assert_eq!(
        String::from_utf8(estimate.to_json()).unwrap(),
        "{\"flops\": 10, \"transcendentals\": 2, \"bytes_accessed\": 64, \"remote_bytes_transferred\": 0}"
    );
}

#[test]
fn block_dimensions_canonicalize_and_compute_slices() {
    assert_eq!(SEMAPHORE_INTERPRET_DTYPE, DType::Int16);
    assert_eq!(SEMAPHORE_MAX_VALUE, 32767);

    assert_eq!(
        BlockDim::canonicalize(None).unwrap(),
        BlockDim::Squeezed
    );
    assert_eq!(
        BlockDim::canonicalize(Some(BlockDimOrInt::Size(8))).unwrap(),
        BlockDim::Blocked(8)
    );
    let element = BlockDim::Element {
        block_size: 4,
        padding: (1, 2),
    };
    assert_eq!(element.dim_size(), 4);
    assert_eq!(element.block_size(), 4);
    assert_eq!(element.to_string(), "Element(4, padding=(1, 2))");
    assert_eq!(BlockDim::Squeezed.dim_size(), 1);
    assert_eq!(BlockDim::Blocked(8).start_index(3).unwrap(), 24);
    assert_eq!(
        element.start_index(3).unwrap(),
        3,
        "Element indexes by start index"
    );
    assert!(BlockDim::BoundedSlice(4).start_index(0).is_err());
    assert_eq!(
        BlockDim::Squeezed.to_string(),
        "Squeezed()"
    );
    assert_eq!(
        BlockDim::canonicalize(Some(BlockDimOrInt::Dim(
            BlockDim::Indirect(3)
        )))
        .unwrap()
        .to_string(),
        "Indirect(3)"
    );

    let dims = vec![
        BlockDim::Blocked(2),
        BlockDim::Squeezed,
        BlockDim::BoundedSlice(5),
    ];
    assert_eq!(block_shape(&dims), vec![2, 1, 5]);
    assert_eq!(ref_block_shape(&dims), vec![2, 5]);
}

#[test]
fn pallas_core_numeric_boundaries_return_source_errors() {
    let error = BlockDim::Blocked(usize::MAX).start_index(2).unwrap_err();
    assert_eq!(source_error(error).class(), SourceErrorClass::OverflowError);

    let grid = core::GridMapping {
        grid: vec![GridMappingDim::Static(1)],
        grid_names: None,
        block_mappings: Vec::new(),
        index_map_avals: Vec::new(),
        vmapped_dims: Vec::new(),
        scratch_avals: Vec::new(),
        num_index_operands: usize::MAX,
        num_inputs: 0,
        num_outputs: 0,
        debug: false,
    };
    let error = grid.check_invariants().unwrap_err();
    assert_eq!(source_error(error).class(), SourceErrorClass::OverflowError);
}

#[test]
fn block_specs_validate_rank_and_defaults() {
    let spec = BlockSpec::new(
        vec![BlockDim::Blocked(4), BlockDim::Squeezed],
        Some(MemorySpace::Default),
    );
    assert!(spec.check_rank("input[0]", &[3, 4]).is_ok());
    let error = spec.check_rank("input[0]", &[3, 4, 5]).unwrap_err();
    assert!(source_error(error)
        .message()
        .contains("Block shape for input[0] (= (Blocked(4), Squeezed())) must have the same number of dimensions"));

    assert_eq!(BlockSpec::empty().memory_space(), MemorySpace::Default);
    assert_eq!(
        BlockSpec::empty().canonical_block_shape(&[3, 4]),
        vec![BlockDim::Squeezed, BlockDim::Squeezed]
    );
    let index_map = BlockSpec::default_index_map(3);
    assert_eq!(
        index_map.call(&[]).unwrap(),
        vec![
            core::GridMapIndex::Index(0),
            core::GridMapIndex::Index(0),
            core::GridMapIndex::Index(0)
        ]
    );

    let scratch = ScratchShape::MemorySpace(MemorySpace::Any, vec![8], DType::Float32);
    assert!(scratch == ScratchShape::MemorySpace(MemorySpace::Any, vec![8], DType::Float32));
    assert!(scratch != ScratchShape::MemorySpace(MemorySpace::Any, vec![4], DType::Float32));

    let _sentinel: NoBlockSpec = NO_BLOCK_SPEC;
}
