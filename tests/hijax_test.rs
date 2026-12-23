//! Port of core cases from `jax/tests/hijax_test.py`.
use jax::experimental::hijax::HiPrimitiveSpec;

#[test]
fn hijax_spec_fields() {
    let spec = HiPrimitiveSpec::new("custom_hi", true);
    assert_eq!(spec.name, "custom_hi");
    assert!(spec.has_effects);
}

#[test]
fn hijax_abstract_hooks_preserve_source_override_errors() {
    let ty = jax::_src::hijax::HiType::new("Foo");
    assert!(ty.lo_ty().unwrap_err().to_string().contains("lowering"));
    assert!(ty.to_ct_aval().unwrap_err().to_string().contains("autodiff"));
    let pspec = jax::_src::hijax::HiPspec::new("FooSpec");
    assert!(pspec.to_lo().unwrap_err().to_string().contains("shard_map"));
}

#[test]
fn hijax_shape_helpers_validate_axis_size_and_move_mapped_axes() {
    let avals = vec![vec![2, 3, 4], vec![5, 6]];
    assert_eq!(
        jax::_src::hijax::unmap_avals(2, &avals, &[Some(0), None]).unwrap(),
        vec![vec![3, 4], vec![5, 6]]
    );
    assert_eq!(
        jax::_src::hijax::bdims_at_front(4, &avals, &[Some(2), None]).unwrap(),
        vec![vec![4, 2, 3], vec![5, 6]]
    );
    assert!(jax::_src::hijax::unmap_avals(9, &avals, &[Some(0), None]).is_err());
}
