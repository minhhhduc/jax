use jaxlib::mosaic::python::{layout_defs, mosaic_gpu, tpu};

#[test]
fn layout_contract_preserves_python_values() {
    let target = layout_defs::TargetTuple::new(2, 4);
    assert_eq!((target.sublanes, target.lanes), (2, 4));
    assert_eq!(layout_defs::Direction::SUBLANES.repr(), "sublanes");
    assert_eq!(layout_defs::REPLICATED.to_string(), "*");
    assert_eq!(layout_defs::REPLICATED.is_false(), false);
    assert_eq!(layout_defs::ImplicitDim::MINOR as i8, -1);
}

#[test]
fn operation_contracts_build_regions_and_defaults() {
    let alloca = mosaic_gpu::alloca_scope(Vec::new(), None, None);
    assert!(alloca.body.argument_types.is_empty());

    let warp = mosaic_gpu::warp_map(vec!["i32".into(), "f32".into()], None, None);
    assert_eq!(warp.body.argument_types, warp.operands);

    let scoped = mosaic_gpu::run_scoped(
        vec!["memref".into()],
        vec!["shared".into()],
        Vec::new(),
        None,
        None,
    );
    assert_eq!(scoped.body.argument_types, scoped.buffer_types);

    assert_eq!(
        tpu::vector_load("v", "base", vec!["i".into()], None, None, None, None).result,
        "v"
    );
    let store = tpu::vector_store(
        "v",
        "base",
        vec!["i".into()],
        None,
        true,
        None,
        None,
        None,
    );
    assert!(store.add);
    assert_eq!(
        tpu::reinterpret_cast("v", "input", None, None, None, None, None).result,
        "v"
    );
}
