use jax::_src::internal_test_util::lax_test_util;

#[test]
fn lax_test_metadata_preserves_source_tables() {
    assert_eq!(lax_test_util::lax_reduce_ops().len(), 14);
    assert_eq!(lax_test_util::lax_named_reduce_ops().len(), 7);
    assert_eq!(lax_test_util::lax_out_dtype_ops()[0].op, "mul");
    assert!(lax_test_util::lax_ops().iter().any(|record| record.op == "lgamma"));
    assert_eq!(lax_test_util::compatible_shapes.len(), 3);
    assert!(lax_test_util::backend_supports_fma("float32"));
    assert!(!lax_test_util::backend_supports_fma("int32"));
}

#[test]
fn lax_batching_helpers_preserve_dimension_contracts() {
    assert_eq!(
        lax_test_util::add_bdim(4, Some(1), &[2, 3]),
        vec![2, 4, 3]
    );
    let dims = lax_test_util::all_bdims(&[&[2, 3][..], &[4][..]]);
    assert!(dims.contains(&vec![None, Some(0)]));
    assert_eq!(lax_test_util::slice_at(&[10, 20, 30], Some(0), 1), vec![20]);
    assert_eq!(
        lax_test_util::args_slice_at(&[vec![1, 2], vec![3, 4]], &[Some(0), None], 1),
        vec![vec![2], vec![3, 4]]
    );
}
