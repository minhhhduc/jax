//! Frontend conversion and abstractification contracts from `core.py`.

use num_bigint::BigInt;
use std::collections::{BTreeMap, BTreeSet};

use jax::_src::core::{
    check_bool_conversion, check_integer_conversion, check_scalar_conversion,
    dimension_as_value, shaped_abstractify, AxisEnv, CoreIrValue, ManualAxisType, SourceError,
    SourceErrorClass,
};
use jax::_src::dtypes::DType;
use jax::_src::pallas::utils::ShapedAbstractValue;
use jax::_src::partition_spec::UnreducedKind;

fn source_error(error: SourceError) -> SourceError {
    error
}

fn int(value: i64) -> BigInt {
    BigInt::from(value)
}

#[test]
fn scalar_and_index_conversion_checks_preserve_source_errors() {
    assert!(check_scalar_conversion(&[]).is_ok());
    let error = check_scalar_conversion(&[int(2)]).unwrap_err();
    assert_eq!(source_error(error).class, SourceErrorClass::TypeError);
    assert!(check_integer_conversion(&[], DType::Int32).is_ok());
    let error = check_integer_conversion(&[int(1)], DType::Int32).unwrap_err();
    assert!(error.message().contains("integer scalar arrays"));
    let error = check_integer_conversion(&[], DType::Float32).unwrap_err();
    assert_eq!(error.class, SourceErrorClass::TypeError);
}

#[test]
fn boolean_conversion_checks_use_array_size_contract() {
    assert!(check_bool_conversion(&int(1)).is_ok());
    let empty = check_bool_conversion(&int(0)).unwrap_err();
    assert!(empty.message().contains("empty array"));
    let many = check_bool_conversion(&int(2)).unwrap_err();
    assert!(many.message().contains("more than one element"));
}

#[test]
fn shaped_abstractify_reuses_registered_host_types() {
    let value: CoreIrValue = std::sync::Arc::new(3_i32);
    let aval = shaped_abstractify(&value).unwrap();
    assert_eq!(aval.shape(), Vec::<usize>::new());
    assert_eq!(aval.dtype(), DType::Int32);

    let unknown: CoreIrValue = std::sync::Arc::new(vec![3_i32]);
    let error = shaped_abstractify(&unknown).unwrap_err();
    assert_eq!(error.class, SourceErrorClass::TypeError);
}

#[test]
fn constant_dimension_as_value_preserves_exact_integer() {
    let value = int(123456789);
    assert_eq!(dimension_as_value(&value), value);
}

#[test]
fn axis_env_pure_updates_preserve_source_metadata() {
    let mut sizes = BTreeMap::new();
    sizes.insert("i".to_owned(), 4);
    let mut spmd = BTreeSet::new();
    spmd.insert("i".to_owned());
    let env = AxisEnv::new(sizes, spmd, BTreeSet::new()).with_axis("j", 2);
    assert_eq!(env.axis_size("i").unwrap(), 4);
    assert_eq!(env.axis_names(), vec!["i".to_owned(), "j".to_owned()]);
    assert!(env.axis_exists("j"));
    assert!(!env.pop_pure("i").axis_exists("i"));
    let extended = env.extend_pure(&[("k".to_owned(), 8)]);
    assert_eq!(extended.axis_size("k").unwrap(), 8);
    let error = env.axis_size("missing").unwrap_err();
    assert_eq!(error.class, SourceErrorClass::NameError);

    let mut explicit = BTreeSet::new();
    explicit.insert("j".to_owned());
    let added = env.add_explicit_mesh_axis_names(&explicit);
    assert!(added.explicit_mesh_axis_names().contains("j"));
    assert!(!added
        .remove_explicit_mesh_axis_names(&explicit)
        .explicit_mesh_axis_names()
        .contains("j"));
}

fn axes(values: &[&str]) -> BTreeSet<String> {
    values.iter().map(|value| (*value).to_owned()).collect()
}

#[test]
fn manual_axis_type_validates_disjoint_state_and_cotangent_swap() {
    let mat = ManualAxisType::new(
        axes(&["v"]),
        axes(&["u"]),
        axes(&["r"]),
        Some(UnreducedKind::Sum),
    )
    .unwrap();
    assert_eq!(mat.unreduced_kind(), Some(UnreducedKind::Sum));
    assert!(mat.vur().contains("v"));
    assert_eq!(mat.invarying(&axes(&["v", "u", "r", "x"])), axes(&["x"]));
    let ct = mat.to_ct_mat().unwrap();
    assert!(ct.reduced().contains("u"));
    assert!(ct.unreduced().contains("r"));
    let sum_only = ManualAxisType::new(BTreeSet::new(), axes(&["u"]), BTreeSet::new(), None)
        .unwrap();
    assert!(sum_only.to_ct_mat().unwrap().unreduced().is_empty());

    let error = ManualAxisType::new(axes(&["x"]), axes(&["x"]), BTreeSet::new(), None)
        .unwrap_err();
    assert!(error.message().contains("varying and unreduced"));
    let error = ManualAxisType::new(
        BTreeSet::new(),
        BTreeSet::new(),
        BTreeSet::new(),
        Some(UnreducedKind::Sum),
    )
    .unwrap_err();
    assert!(error.message().contains("unreduced_kind"));
}
