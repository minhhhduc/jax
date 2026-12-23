//! Port checks for `GridSpec`, dynamic-bound unzipping and the aval memory
//! helpers in `jax/_src/pallas/core.py`.

use jax::_src::core::{
    AbstractValueRef, MemorySpace as AvalMemorySpace, ShapedArray,
};
use jax::_src::dtypes::DType;
use jax::_src::pallas::core::{
    self, BlockDim, BlockSpec, GridMappingDim, GridSpec, GridSpecInput, MemorySpace,
    RustTreeMismatch, ScratchShape, get_memory_space_aval, get_sds,
    rusttreedef_mismatch_err_msg, unzip_dynamic_grid_bounds,
};
use jax::_src::state::types::AbstractRef;
use num_bigint::BigInt;

fn shaped(shape: &[usize], dtype: DType, space: AvalMemorySpace) -> AbstractValueRef {
    AbstractValueRef::new(ShapedArray::new_with(
        shape.iter().map(|&dim| BigInt::from(dim)).collect(),
        dtype,
        false,
        None,
        None,
        space,
        None,
    ))
}

#[test]
fn grid_specs_normalize_their_grid_forms() {
    let spec = GridSpec::new(GridSpecInput::Single(8), Vec::new(), Vec::new(), Vec::new()).unwrap();
    assert_eq!(spec.grid, vec![GridMappingDim::Static(8)]);
    assert!(spec.grid_names.is_none());

    let in_specs = vec![Some(BlockSpec::new(
        vec![BlockDim::Blocked(2)],
        Some(MemorySpace::Default),
    ))];
    let spec = GridSpec::new(
        GridSpecInput::Tuple(vec![4, 2]),
        in_specs.clone(),
        Vec::new(),
        vec![ScratchShape::MemorySpace(
            MemorySpace::Any,
            vec![2],
            DType::Float32,
        )],
    )
    .unwrap();
    assert_eq!(
        spec.grid,
        vec![GridMappingDim::Static(4), GridMappingDim::Static(2)]
    );
    assert_eq!(spec.in_specs, in_specs);
    assert_eq!(spec.scratch_shapes.len(), 1);

    let spec = GridSpec::new(
        GridSpecInput::Named(vec![("i".to_owned(), 4), ("j".to_owned(), 2)]),
        Vec::new(),
        Vec::new(),
        Vec::new(),
    )
    .unwrap();
    assert_eq!(spec.grid_names, Some(vec!["i".to_owned(), "j".to_owned()]));
    assert_eq!(spec.grid.len(), 2);

    let dynamic = GridSpec::new(
        GridSpecInput::Dimensions(vec![
            GridMappingDim::Static(4),
            GridMappingDim::Dynamic(core::DYNAMIC_GRID_DIM),
        ]),
        Vec::new(),
        Vec::new(),
        Vec::new(),
    )
    .unwrap();
    assert_eq!(dynamic.grid[1], GridMappingDim::Dynamic(core::DYNAMIC_GRID_DIM));
    assert!(dynamic.grid_names.is_none());

    let named_dynamic = GridSpec::new(
        GridSpecInput::NamedDimensions(vec![
            ("i".to_owned(), GridMappingDim::Static(4)),
            ("j".to_owned(), GridMappingDim::Dynamic(core::DYNAMIC_GRID_DIM)),
        ]),
        Vec::new(),
        Vec::new(),
        Vec::new(),
    )
    .unwrap();
    assert_eq!(named_dynamic.grid_names, Some(vec!["i".to_owned(), "j".to_owned()]));
    assert_eq!(named_dynamic.grid[1], GridMappingDim::Dynamic(core::DYNAMIC_GRID_DIM));
}

#[test]
fn dynamic_bounds_unzip_and_clear() {
    let spec = GridSpec {
        grid: vec![
            GridMappingDim::Static(4),
            GridMappingDim::Dynamic(core::DYNAMIC_GRID_DIM),
        ],
        grid_names: None,
        in_specs: Vec::new(),
        out_specs: Vec::new(),
        scratch_shapes: Vec::new(),
    };
    let (static_grid, dynamic) = unzip_dynamic_grid_bounds(&spec, false);
    assert_eq!(
        static_grid,
        vec![Some(GridMappingDim::Static(4)), None]
    );
    assert_eq!(dynamic.len(), 1);
    assert_eq!(dynamic[0], GridMappingDim::Dynamic(core::DYNAMIC_GRID_DIM));

    let (kept, dynamic) = unzip_dynamic_grid_bounds(&spec, true);
    assert_eq!(
        kept[1],
        Some(GridMappingDim::Dynamic(core::DYNAMIC_GRID_DIM))
    );
    assert_eq!(dynamic.len(), 1);
}

#[test]
fn rusttree_mismatch_messages_match_the_source() {
    let message = rusttreedef_mismatch_err_msg(
        "in_avals",
        "in_specs",
        &[RustTreeMismatch {
            path: "['x']".to_owned(),
            thing1: "ShapedArray".to_owned(),
            thing2: "BlockSpec".to_owned(),
            explanation: "the tree structures differ".to_owned(),
        }],
    );
    assert_eq!(
        message,
        "RustTree for in_avals and in_specs do not match. There are 1 mismatches, including:\n    \
         * at ['x'], in_avals is a ShapedArray but in_specs is a BlockSpec, so the tree \
         structures differ"
    );
    assert!(rusttreedef_mismatch_err_msg("a", "b", &[]).contains("There are 0 mismatches"));
}

#[test]
fn memory_space_queries_and_descriptors() {
    // Host arrays report the host space; device arrays report none.
    assert_eq!(
        get_memory_space_aval(&shaped(&[2], DType::Float32, AvalMemorySpace::Host)).unwrap(),
        Some(AvalMemorySpace::Host)
    );
    assert_eq!(
        get_memory_space_aval(&shaped(&[2], DType::Float32, AvalMemorySpace::Device)).unwrap(),
        None
    );

    // Refs report their space, or recurse into the inner aval.
    let inner = shaped(&[4], DType::Float32, AvalMemorySpace::Device);
    let reference = AbstractValueRef::new(
        AbstractRef::new(inner.clone(), Some(AvalMemorySpace::Any), None).unwrap(),
    );
    assert_eq!(
        get_memory_space_aval(&reference).unwrap(),
        Some(AvalMemorySpace::Any)
    );
    // Descriptors carry shape/dtype and the mapped pallas space.
    let descriptor = get_sds(&shaped(&[2, 3], DType::Float32, AvalMemorySpace::Device)).unwrap();
    assert_eq!(
        descriptor.inner_aval().comparison().unwrap().shape,
        vec![BigInt::from(2), BigInt::from(3)]
    );
    assert_eq!(descriptor.memory_space(), Some(&MemorySpace::Default));
    let any_ref = AbstractValueRef::new(
        AbstractRef::new(
            shaped(&[1], DType::Int32, AvalMemorySpace::Device),
            Some(AvalMemorySpace::Any),
            None,
        )
        .unwrap(),
    );
    assert_eq!(
        get_sds(&any_ref).unwrap().memory_space(),
        Some(&MemorySpace::Any)
    );
}
