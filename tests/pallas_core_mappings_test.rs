//! Port checks for the pallas core ref transforms, `BlockMapping` and
//! `GridMapping`.

use std::sync::Arc;


use num_bigint::BigInt;

use jax::_src::core::{
    AbstractValueRef, Atom, CoreIrValue, Effects, Jaxpr, JaxprConstructionRuntime,
    JaxprEqnContextProvider, Literal, MemorySpace as AvalMemorySpace,
    ShapedArray, SourceError, Var,
};
use jax::_src::dtypes::DType;
use jax::_src::ndarray_host::{NdArrayValue, NdArrayScalar};
use jax::_src::pallas::core::{
    self, BlockDim, BlockMapping, Buffered, BufferCount, GridMapping, GridMappingDim, OpSlice,
    PadTransform, UnpadRefTransform, pad_ref, undo_transforms,
};
use jax::_src::state::types::{AbstractRef, RefTarget, Transform, TransformedRef};

struct EmptyCtxProvider;

impl JaxprEqnContextProvider for EmptyCtxProvider {
    fn current_xla_metadata(&self) -> Result<Option<Vec<(String, CoreIrValue)>>, SourceError> {
        Ok(None)
    }
    fn jaxpr_eqn_ctx_values(&self) -> Result<Vec<CoreIrValue>, SourceError> {
        Ok(Vec::new())
    }
}

impl JaxprConstructionRuntime for EmptyCtxProvider {
    fn enable_checks(&self) -> bool {
        false
    }
}

fn shaped(shape: &[usize], dtype: DType) -> AbstractValueRef {
    AbstractValueRef::new(ShapedArray::new(
        shape.iter().map(|&dim| BigInt::from(dim)).collect(),
        dtype,
        false,
    ))
}

fn ref_aval(shape: &[usize], dtype: DType) -> AbstractValueRef {
    AbstractValueRef::new(
        AbstractRef::new(shaped(shape, dtype), Some(AvalMemorySpace::Device), None).unwrap(),
    )
}

/// A jaxpr with the given outvars (literals or vars) and no equations.
fn outvar_jaxpr(outvars: Vec<Atom>, invars: Vec<Var>) -> Jaxpr {
    Jaxpr::new_normal(
        &EmptyCtxProvider,
        Vec::new(),
        invars,
        outvars,
        Vec::new(),
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap()
}

fn int32_literal(value: i32) -> Atom {
    Atom::Literal(Literal::new(
        Arc::new(NdArrayValue::scalar(NdArrayScalar::I64(i64::from(value))).unwrap()) as CoreIrValue,
        shaped(&[], DType::Int32),
    ))
}

fn source_error(error: jax::_src::core::CoreIrError) -> SourceError {
    match error {
        jax::_src::core::CoreIrError::Source(error) => error,
        other => panic!("expected a source error, got {other:?}"),
    }
}

#[test]
fn pad_transforms_validate_and_reverse() {
    let aval = shaped(&[3, 4], DType::Float32);
    let pad = PadTransform {
        shape: vec![8, 4],
    };
    let padded = pad.transform_type(&aval).unwrap();
    assert_eq!(
        padded.comparison().unwrap().shape,
        vec![BigInt::from(8), BigInt::from(4)]
    );

    let error = pad
        .transform_type(&shaped(&[3, 4, 5], DType::Float32))
        .unwrap_err();
    assert!(source_error(error).message().contains("does not match ref rank"));
    let error = PadTransform { shape: vec![2, 4] }
        .transform_type(&aval)
        .unwrap_err();
    assert!(source_error(error)
        .message()
        .contains("cannot be smaller than original dim"));
    let error = PadTransform { shape: vec![8] }
        .transform_type(&shaped(&[], DType::Float32))
        .unwrap_err();
    assert!(source_error(error).message().contains("does not match ref rank"));

    // undo returns the matching unpad transform.
    let undo = pad.undo(&padded).unwrap();
    let _ = format!("{undo:?}");
    assert!(undo.pretty_print(&jax::_src::core::JaxprPpContext::new(None)).to_string().contains("unpad"));

    // undo_transforms over a single pad transform.
    let undos = undo_transforms(&aval, &[Arc::new(pad.clone()) as Arc<dyn Transform>]).unwrap();
    assert_eq!(undos.len(), 1);
    assert!(undo_transforms(&aval, &[]).unwrap().is_empty());

    // pad_ref appends the transform to a ref view.
    let target = Arc::new(NdArrayValue::from_vec_f32(vec![0.0])) as CoreIrValue;
    let reference = TransformedRef::new(RefTarget::Single(target), Vec::new()).unwrap();
    let padded_ref = pad_ref(&reference, &[2]).unwrap();
    assert_eq!(padded_ref.transforms().len(), 1);
    let _ = UnpadRefTransform { shape: vec![1] };
}

#[test]
fn block_mappings_check_their_invariants() {
    let block_shape = vec![BlockDim::Blocked(2), BlockDim::Squeezed];
    let block_aval = ref_aval(&[2], DType::Float32);
    let array_aval = shaped(&[4, 5], DType::Float32);
    let index_map = outvar_jaxpr(vec![int32_literal(0), int32_literal(0)], Vec::new());

    let mapping = BlockMapping::new(
        block_shape.clone(),
        block_aval.clone(),
        index_map.clone(),
        array_aval.clone(),
        "x".to_owned(),
        None,
        false,
        false,
    )
    .unwrap();
    assert!(mapping.has_trivial_window() == false, "block 2x1 is not the full array");
    assert!(format!("{mapping}").contains("BlockMapping(block_shape="));

    // A full-array block with zero index map is trivial.
    let full = BlockMapping::new(
        vec![BlockDim::Blocked(4), BlockDim::Blocked(5)],
        ref_aval(&[4, 5], DType::Float32),
        outvar_jaxpr(vec![int32_literal(0), int32_literal(0)], Vec::new()),
        array_aval.clone(),
        "x".to_owned(),
        None,
        false,
        false,
    )
    .unwrap();
    assert!(full.has_trivial_window());

    // A non-literal index map is not trivial.
    let var = Var::new(shaped(&[], DType::Int32));
    let not_trivial = BlockMapping::new(
        vec![BlockDim::Blocked(4), BlockDim::Blocked(5)],
        ref_aval(&[4, 5], DType::Float32),
        outvar_jaxpr(vec![Atom::Var(var)], Vec::new()),
        array_aval.clone(),
        "x".to_owned(),
        None,
        false,
        false,
    )
    .unwrap();
    assert!(!not_trivial.has_trivial_window());

    // Block shape must match the ref block shape.
    let error = BlockMapping::new(
        block_shape.clone(),
        ref_aval(&[3], DType::Float32),
        index_map.clone(),
        array_aval.clone(),
        "x".to_owned(),
        None,
        false,
        false,
    )
    .unwrap_err();
    assert!(source_error(error).message().contains("ref block shape"));

    // Rank mismatch.
    let error = BlockMapping::new(
        block_shape,
        block_aval,
        index_map.clone(),
        shaped(&[4], DType::Float32),
        "x".to_owned(),
        None,
        false,
        false,
    )
    .unwrap_err();
    assert!(source_error(error).message().contains("block dims for an array of rank"));

    // Captured constants are rejected unless allowed.
    let constvar = Var::new(shaped(&[], DType::Float32));
    let with_consts = Jaxpr::new_normal(
        &EmptyCtxProvider,
        vec![constvar],
        Vec::new(),
        vec![int32_literal(0), int32_literal(0)],
        Vec::new(),
        Effects::new(),
        None,
        false,
        Some(vec![Arc::new(NdArrayValue::from_vec_f32(vec![1.0])) as CoreIrValue]),
    )
    .unwrap();
    let error = BlockMapping::new(
        vec![BlockDim::Blocked(4), BlockDim::Blocked(5)],
        ref_aval(&[4, 5], DType::Float32),
        with_consts.clone(),
        array_aval.clone(),
        "y".to_owned(),
        None,
        false,
        false,
    )
    .unwrap_err();
    assert!(source_error(error)
        .message()
        .contains("BlockMapping for y has captured constants"));

    // Allowed consts pass the post-init check but still need shape agreement.
    let mapping = BlockMapping::new(
        vec![BlockDim::Blocked(4), BlockDim::Blocked(5)],
        ref_aval(&[4, 5], DType::Float32),
        with_consts,
        array_aval,
        "y".to_owned(),
        None,
        false,
        true,
    )
    .unwrap();
    assert_eq!(mapping.origin, "y");
}

#[test]
fn grid_mappings_expose_operand_slices_and_shapes() {
    let block_shape = vec![BlockDim::Blocked(2)];
    let index_map_invars = vec![
        Var::new(shaped(&[], DType::Int32)),
        Var::new(shaped(&[], DType::Int32)),
        Var::new(shaped(&[2], DType::Int32)),
    ];
    let mapping = BlockMapping::new(
        block_shape,
        ref_aval(&[2], DType::Float32),
        outvar_jaxpr(vec![int32_literal(0)], index_map_invars.clone()),
        shaped(&[8], DType::Float32),
        "x".to_owned(),
        Buffered::with_count(BufferCount::Single(2)).ok(),
        false,
        false,
    )
    .unwrap();
    let grid = GridMapping {
        grid: vec![GridMappingDim::Static(4), GridMappingDim::Static(2)],
        grid_names: Some(vec!["i".to_owned(), "j".to_owned()]),
        block_mappings: vec![mapping.clone(), mapping],
        index_map_avals: vec![
            shaped(&[], DType::Int32),
            shaped(&[], DType::Int32),
            shaped(&[2], DType::Int32),
        ],
        vmapped_dims: vec![1],
        scratch_avals: vec![shaped(&[4], DType::Float32)],
        num_index_operands: 1,
        num_inputs: 1,
        num_outputs: 1,
        debug: false,
    };
    assert!(grid.check_invariants().is_ok());
    assert_eq!(grid.num_dynamic_grid_bounds(), 0);
    assert_eq!(grid.static_grid().unwrap(), vec![4, 2]);
    assert_eq!(grid.num_scratch_operands(), 1);
    assert_eq!(
        grid.in_shapes(),
        vec![
            (vec![BigInt::from(2)], DType::Int32),
            (vec![BigInt::from(8)], DType::Float32),
        ]
    );
    grid.trace_env(|| {
        let context = core::axis_frame().expect("grid context");
        assert_eq!(context.grid, grid.grid);
        assert_eq!(context.mapped_dims, grid.vmapped_dims);
    });
    assert!(core::axis_frame().is_err());
    assert_eq!(grid.slice_index_ops(), OpSlice::Index(0, 1));
    assert_eq!(grid.slice_block_ops(), OpSlice::Index(1, 3));
    assert_eq!(grid.slice_scratch_ops(), OpSlice::Tail(1));
    assert_eq!(grid.block_mappings_output().len(), 1);
    assert_eq!(grid.out_shapes().len(), 1);
    assert_eq!(grid.out_shapes()[0].1, DType::Float32);

    // Block count must match inputs + outputs.
    let bad = GridMapping {
        num_outputs: 2,
        ..grid.clone()
    };
    assert!(bad.check_invariants().is_err());

    let bad_index_map = GridMapping {
        index_map_avals: vec![shaped(&[], DType::Int32)],
        ..grid.clone()
    };
    assert!(bad_index_map.check_invariants().is_err());

    let malformed_outputs = GridMapping {
        num_inputs: usize::MAX,
        num_outputs: 1,
        ..grid.clone()
    };
    assert!(malformed_outputs.block_mappings_output().is_empty());

    // vmapped dims must be in range.
    let bad = GridMapping {
        vmapped_dims: vec![5],
        ..grid.clone()
    };
    assert!(bad.check_invariants().is_err());

    // A dynamic grid bound rejects static_grid.
    let dynamic = GridMapping {
        grid: vec![GridMappingDim::Dynamic(core::DYNAMIC_GRID_DIM)],
        grid_names: None,
        index_map_avals: vec![
            shaped(&[], DType::Int32),
            shaped(&[], DType::Int32),
            shaped(&[2], DType::Int32),
        ],
        vmapped_dims: Vec::new(),
        num_index_operands: 2,
        ..grid.clone()
    };
    assert!(dynamic.check_invariants().is_ok());
    assert_eq!(dynamic.num_dynamic_grid_bounds(), 1);
    assert!(source_error(dynamic.static_grid().unwrap_err())
        .message()
        .contains("Expected a grid with fully static bounds"));

    // replace re-validates.
    let replaced = grid.replace(None, None, Some(1), None).unwrap();
    assert_eq!(replaced.num_outputs, 1);
}
