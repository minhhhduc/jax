//! Port of `jax/tests/lax_numpy_hijax_test.py`.

use std::sync::Arc;

use jax::_src::core::CoreIrValue;
use jax::_src::dtypes::DType;
use jax::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
use jax::_src::numpy::array_methods::{register_jax_array_methods, ARRAY_METHOD_REGISTRATION};
use jax::_src::numpy::hijax::{
    EinsumContract, EinsumOptimize, NonzeroContract, SearchSortedContract,
};
use jax::_src::hijax::HiPrimitiveSpec;

fn host(shape: &[usize], storage: NdArrayStorage) -> CoreIrValue {
    Arc::new(NdArrayValue::from_storage(shape.to_vec(), storage).unwrap()) as CoreIrValue
}

#[test]
fn hijax_primitive_spec_is_present() {
    let _ = std::any::type_name::<HiPrimitiveSpec>();
}

#[test]
fn array_method_registration_matches_source_groups() {
    let registration = register_jax_array_methods();
    assert_eq!(registration, ARRAY_METHOD_REGISTRATION);
    assert!(registration.methods.contains(&"reshape"));
    assert!(registration.operators.contains(&"matmul"));
    assert!(registration.properties.contains(&"at"));
    assert_eq!(registration.implementation_only_methods, &["_unstack"]);
}

#[test]
fn hijax_numpy_contracts_validate_and_normalize_parameters() {
    let sorted = host(&[3], NdArrayStorage::F32(vec![1.0, 3.0, 5.0]));
    let query = host(&[2], NdArrayStorage::F32(vec![2.0, 4.0]));
    let search = SearchSortedContract::new(
        &sorted,
        &query,
        "left",
        0,
        0,
        "scan",
        DType::Int32,
    )
    .unwrap();
    assert_eq!(search.out_shape, vec![2]);
    assert!(SearchSortedContract::new(
        &sorted,
        &query,
        "middle",
        0,
        0,
        "scan",
        DType::Int32,
    )
    .is_err());

    let values = host(&[2, 3], NdArrayStorage::F32(vec![0.0, 1.0, 0.0, 2.0, 0.0, 0.0]));
    let fill = host(&[], NdArrayStorage::I32(vec![-1]));
    let nonzero = NonzeroContract::new(
        &values,
        4,
        None,
        &[&fill, &fill],
        DType::Int32,
    )
    .unwrap();
    assert_eq!(nonzero.axes, vec![0, 1]);
    assert_eq!(nonzero.out_shape, vec![4]);
    assert!(NonzeroContract::new(&values, 4, Some(&[0, 0]), &[], DType::Int32).is_err());

    let einsum = EinsumContract::new(
        "ij, jk -> ik",
        &[&[2, 2], &[2, 2]],
        EinsumOptimize::Auto,
        None,
        None,
    )
    .unwrap();
    assert_eq!(einsum.subscripts, "ij,jk->ik");
    let (shape, data) = einsum
        .execute_f64(&[
            (&[2, 2], &[1.0, 2.0, 3.0, 4.0]),
            (&[2, 2], &[5.0, 6.0, 7.0, 8.0]),
        ])
        .unwrap();
    assert_eq!(shape, vec![2, 2]);
    assert_eq!(data, vec![19.0, 22.0, 43.0, 50.0]);
}
