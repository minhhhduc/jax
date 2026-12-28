use std::collections::BTreeSet;

use jax::_src::api::{
    normalize_argnums, validate_device_put_options, validate_grad_contract,
    validate_jacfwd_input, validate_jacfwd_output, validate_jvp_contract,
    validate_reduce_axes_empty, validate_vmap_axis_size,
};
use jax::_src::core::SourceErrorClass;
use jax::_src::dtypes::{DType, DTypeKind};
use jax::_src::ndarray_host::NdArrayValue;
use jax::_src::mesh::AxisType;
use jax::_src::partition_spec::{PartitionInput, PartitionSpec};
use jax::_src::shard_map::{
    SpecErrorType, spec_to_names, used_axis_names, validate_axis_names, validate_infer_axes,
    validate_spec_shapes, validate_specs,
};
use jax::Array;

fn error_class<T: std::fmt::Debug>(
    result: Result<T, jax::_src::core::CoreIrError>,
) -> SourceErrorClass {
    result.unwrap_err().source_class().unwrap()
}

fn spec(axis: &str) -> std::sync::Arc<PartitionSpec> {
    PartitionSpec::new(
        vec![PartitionInput::Axis(axis.to_owned())],
        BTreeSet::new(),
        BTreeSet::new(),
        None,
    )
    .unwrap()
}

#[test]
fn api_derivative_contracts_match_source_boundaries() {
    assert_eq!(normalize_argnums(&[0, -1], 3).unwrap(), vec![0, 2]);
    assert_eq!(
        error_class(normalize_argnums(&[3], 3)),
        SourceErrorClass::ValueError
    );
    assert_eq!(
        error_class(validate_reduce_axes_empty(true)),
        SourceErrorClass::NotImplementedError
    );
    validate_reduce_axes_empty(false).unwrap();

    validate_grad_contract(&[0], &[DType::Float32], &[], DType::Float32, false, false)
        .unwrap();
    assert_eq!(
        error_class(validate_grad_contract(
            &[0],
            &[DType::Int32],
            &[],
            DType::Float32,
            false,
            false,
        )),
        SourceErrorClass::TypeError
    );
    assert_eq!(
        error_class(validate_grad_contract(
            &[0],
            &[DType::Float32],
            &[2],
            DType::Float32,
            false,
            false,
        )),
        SourceErrorClass::TypeError
    );
}

#[test]
fn api_jvp_vmap_and_jacfwd_contracts_validate_before_tracing() {
    let primal = Array::from_host(NdArrayValue::from_vec_f32(vec![1.0, 2.0]));
    let tangent = Array::from_host(NdArrayValue::from_vec_f32(vec![3.0, 4.0]));
    validate_jvp_contract(&[&primal], &[&tangent]).unwrap();

    let wrong_dtype = Array::from_host(NdArrayValue::from_vec_f64(vec![3.0, 4.0]));
    assert_eq!(
        error_class(validate_jvp_contract(&[&primal], &[&wrong_dtype])),
        SourceErrorClass::TypeError
    );
    let wrong_shape = Array::from_host(NdArrayValue::from_vec_f32(vec![3.0]));
    assert_eq!(
        error_class(validate_jvp_contract(&[&primal], &[&wrong_shape])),
        SourceErrorClass::ValueError
    );

    assert_eq!(validate_vmap_axis_size(&[4, 4], None).unwrap(), 4);
    assert_eq!(validate_vmap_axis_size(&[], Some(3)).unwrap(), 3);
    assert_eq!(
        error_class(validate_vmap_axis_size(&[4, 5], None)),
        SourceErrorClass::ValueError
    );
    assert_eq!(
        error_class(validate_vmap_axis_size(&[], None)),
        SourceErrorClass::ValueError
    );

    validate_jacfwd_input(DType::Float32, false).unwrap();
    validate_jacfwd_input(DType::Complex64, true).unwrap();
    validate_jacfwd_output(DType::Complex64, true).unwrap();
    assert_eq!(
        error_class(validate_jacfwd_input(DType::Int32, false)),
        SourceErrorClass::TypeError
    );
    assert_eq!(
        error_class(validate_jacfwd_output(DType::Float32, true)),
        SourceErrorClass::TypeError
    );
    validate_device_put_options(false, Some(true)).unwrap();
    assert_eq!(
        error_class(validate_device_put_options(true, Some(true))),
        SourceErrorClass::ValueError
    );
}

#[test]
fn shard_map_specs_and_mesh_axes_match_frontend_contract() {
    let x = spec("x");
    assert_eq!(spec_to_names(&x)[&0], vec!["x"]);
    assert_eq!(used_axis_names(&x), BTreeSet::from(["x".to_owned()]));

    let mesh_axes = vec!["x".to_owned(), "y".to_owned()];
    let already_manual = BTreeSet::from(["y".to_owned()]);
    let selected = validate_axis_names(&mesh_axes, &already_manual, &BTreeSet::new()).unwrap();
    assert_eq!(selected, BTreeSet::from(["x".to_owned()]));
    assert_eq!(
        error_class(validate_axis_names(
            &mesh_axes,
            &already_manual,
            &BTreeSet::from(["z".to_owned()]),
        )),
        SourceErrorClass::ValueError
    );
    assert_eq!(
        error_class(validate_axis_names(
            &mesh_axes,
            &BTreeSet::from(["x".to_owned(), "y".to_owned()]),
            &BTreeSet::new(),
        )),
        SourceErrorClass::ValueError
    );

    validate_infer_axes(
        true,
        &mesh_axes,
        &[AxisType::Explicit, AxisType::Auto],
        &BTreeSet::from(["x".to_owned()]),
    )
    .unwrap();
    assert_eq!(
        error_class(validate_infer_axes(
            true,
            &mesh_axes,
            &[AxisType::Auto, AxisType::Explicit],
            &BTreeSet::from(["x".to_owned()]),
        )),
        SourceErrorClass::TypeError
    );

    let refs = [&*x];
    let manual = BTreeSet::from(["x".to_owned()]);
    validate_specs(SpecErrorType::Input, Some(&refs), &manual).unwrap();
    assert_eq!(
        error_class(validate_specs(SpecErrorType::Input, None, &manual)),
        SourceErrorClass::TypeError
    );
    let y = spec("y");
    assert_eq!(
        error_class(validate_specs(SpecErrorType::Output, Some(&[&*y]), &manual)),
        SourceErrorClass::ValueError
    );
}

#[test]
fn shard_map_spec_shapes_validate_rank_and_divisibility() {
    let x = spec("x");
    let refs = [&*x];
    let shape = [8usize];
    let shapes = [&shape[..]];
    let axes = vec!["x".to_owned()];
    validate_spec_shapes(SpecErrorType::Input, &refs, &shapes, &axes, &[2]).unwrap();

    let bad_shape = [7usize];
    assert_eq!(
        error_class(validate_spec_shapes(
            SpecErrorType::Input,
            &refs,
            &[&bad_shape[..]],
            &axes,
            &[2],
        )),
        SourceErrorClass::ValueError
    );
    let scalar = [];
    assert_eq!(
        error_class(validate_spec_shapes(
            SpecErrorType::Input,
            &refs,
            &[&scalar[..]],
            &axes,
            &[2],
        )),
        SourceErrorClass::ValueError
    );
}

#[test]
fn dtype_kind_catalog_remains_the_contract_source() {
    assert_eq!(DType::Float32.kind(), DTypeKind::RealFloating);
    assert_eq!(DType::Complex64.kind(), DTypeKind::ComplexFloating);
}
