//! Port checks for the `jax/_src/pallas/mosaic_gpu/core.py` data model.

use jax::_src::core::{CoreIrError, SourceError};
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
        &[IndexPart::Full, IndexPart::Slice { start: Some(1), stop: Some(3), step: Some(1) }],
        &shape
    ));
    assert!(!is_trivial_index(
        &[IndexPart::Full, IndexPart::Slice { start: None, stop: None, step: Some(2) }],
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
    assert!(source_error(out_of_range.validate().unwrap_err())
        .message()
        .contains("collective_id must be in [0, 32), got 32"));

    let only_space = CompilerParams {
        profile_space: 8,
        ..CompilerParams::default()
    };
    assert!(source_error(only_space.validate().unwrap_err())
        .message()
        .contains("Either both profile_space and profile_dir must be set, or neither."));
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
    assert!(source_error(ref_group_size(&[boolean]).unwrap_err())
        .message()
        .contains("Unsupported dtype: bool"));
    let complex = RefShape {
        shape: &[2],
        dtype: DType::Complex64,
    };
    assert!(ref_group_size(&[complex]).is_err());

    let subbyte = RefShape {
        shape: &[1],
        dtype: DType::Int4,
    };
    assert!(source_error(ref_group_size(&[subbyte]).unwrap_err())
        .message()
        .contains("Only byte-aligned shapes are supported. Got shape: int4[1]"));

    assert_eq!(align_to(100, 1024).unwrap(), 1024);
    assert_eq!(align_to(1024, 1024).unwrap(), 1024);
    assert_eq!(align_to(0, 7).unwrap(), 0);
    assert_eq!(align_to(-2000, 1024).unwrap(), -1024);
    assert!(align_to(0, 0).is_err());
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
    assert!(source_error(new_ref_union(&[smem, tmem]).unwrap_err())
        .message()
        .contains("All aliased Refs must have the same memory space (SMEM or TMEM). Got [smem, tmem]."));

    assert!(source_error(new_ref_union(&[]).unwrap_err())
        .message()
        .contains("RefUnion requires at least one aliased reference"));
}
