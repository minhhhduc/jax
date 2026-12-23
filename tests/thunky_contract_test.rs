//! Contract checks for `jax._src.thunky` frontend descriptors.

use jax::_src::core::SourceErrorClass;
use jax::_src::dtypes::DType;
use jax::_src::thunky::thunky::{
    SliceSpec, all_gather, all_reduce, all_to_all, async_start, call_jax, collective_group,
    collective_permute, cond, copy, custom_call, memset, memzero,
    normalize_collective_permute_pairs, ptx_kernel, reduce_scatter, switch,
    validate_axis_index_groups, validate_axis_index_groups_for_size, validate_memset_value,
    while_loop,
};

fn f32_slice(shape: &[usize]) -> SliceSpec {
    SliceSpec::whole(shape.to_vec(), DType::Float32).unwrap()
}

#[test]
fn buffer_and_native_descriptor_contracts_validate() {
    let src = f32_slice(&[2, 4]);
    let dst = SliceSpec::new(16, vec![2, 4], DType::Float32).unwrap();
    assert_eq!(src.nbytes().unwrap(), 32);
    memzero(&src).unwrap();
    memset(&src, 0).unwrap();
    validate_memset_value(&src, DType::Float32).unwrap();
    copy(&src, &dst).unwrap();
    assert!(memset(&SliceSpec::whole(vec![2, 4], DType::Float64).unwrap(), 0).is_err());
    assert!(validate_memset_value(&src, DType::Float64).is_err());

    let ptx = ptx_kernel(&[src.clone()], &[true], "kernel", "ptx", None, None, 0).unwrap();
    assert_eq!(ptx.grid_dim, [1, 1, 1]);
    assert_eq!(ptx.block_dim, [1, 1, 1]);
    assert!(ptx_kernel(&[src.clone()], &[], "kernel", "ptx", None, None, 0).is_err());

    let call = custom_call(
        "target",
        &[src.clone()],
        &[dst.clone()],
        Some(&[
            ("z", serde_json::json!(2)),
            ("a", serde_json::json!({"n": 1})),
        ]),
    )
    .unwrap();
    assert_eq!(call.backend_config[0].0, "a");
    assert_eq!(call.backend_config[1].0, "z");
    assert_eq!(call.backend_config[0].1["n"], 1);
    assert_eq!(call_jax(&[src], &[dst]).unwrap().outputs.len(), 1);
}

#[test]
fn control_flow_and_async_contracts_match_source_validation() {
    let bool_scalar = SliceSpec::whole(Vec::<usize>::new(), DType::Bool).unwrap();
    let int_scalar = SliceSpec::whole(Vec::<usize>::new(), DType::Int32).unwrap();
    cond(&bool_scalar).unwrap();
    switch(&int_scalar, 3).unwrap();
    while_loop(&bool_scalar).unwrap();
    assert!(switch(&bool_scalar, 3).is_err());
    assert_eq!(
        async_start(2, "computation", Some(true))
            .unwrap()
            .stream_kind,
        "communication"
    );
    assert!(async_start(0, "other", None).is_err());
}

#[test]
fn collective_contracts_validate_sizes_groups_and_pairs() {
    let src = f32_slice(&[4]);
    let dst = f32_slice(&[4]);
    all_reduce(&src, &dst).unwrap();
    all_gather(&src, &dst).unwrap();
    reduce_scatter(&src, &dst).unwrap();
    all_to_all(&[src.clone()], &[dst.clone()], true, 2).unwrap();
    collective_permute(&src, &dst, &[(0, 1), (1, 0)], 2).unwrap();
    assert_eq!(
        normalize_collective_permute_pairs(&[(2, 3), (3, 2)], 2).unwrap(),
        [(0, 1), (1, 0)]
    );
    assert!(collective_permute(&src, &dst, &[(0, 1), (0, 0)], 2).is_err());
    assert!(normalize_collective_permute_pairs(&[(0, 1)], 0).is_err());
    validate_axis_index_groups(Some(&[vec![0], vec![1]])).unwrap();
    validate_axis_index_groups_for_size(Some(&[vec![0], vec![1]]), 2).unwrap();
    assert!(validate_axis_index_groups(Some(&[vec![0], vec![0]])).is_err());
    assert!(validate_axis_index_groups_for_size(Some(&[vec![0]]), 2).is_err());
    collective_group(&["thunky.all_reduce", "thunky.all_gather"]).unwrap();
    assert!(collective_group(&["thunky.memzero"]).is_err());
}

#[test]
fn source_errors_keep_their_class() {
    let error = switch(&SliceSpec::whole(vec![1], DType::Bool).unwrap(), 2).unwrap_err();
    assert_eq!(error.source_class(), Some(SourceErrorClass::ValueError));
}
