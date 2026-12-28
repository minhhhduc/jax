use std::sync::Arc;

use jax::_src::core::CoreIrValue;
use jax::_src::dtypes::DType;
use jax::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
use jax::_src::numpy::array_methods::register_jax_array_methods;
use jax::_src::numpy::hijax::{EinsumContract, EinsumOptimize, NonzeroContract, SearchSortedContract};

fn host(shape: &[usize], storage: NdArrayStorage) -> CoreIrValue {
    Arc::new(NdArrayValue::from_storage(shape.to_vec(), storage).unwrap()) as CoreIrValue
}

#[test]
fn array_method_registration_and_hijax_descriptors_match_source() {
    let registration = register_jax_array_methods();
    registration.validate().unwrap();
    assert!(registration.operators.contains(&"matmul"));
    assert!(registration.methods.contains(&"searchsorted"));
    assert!(registration.properties.contains(&"at"));
    assert_eq!(registration.implementation_only_methods, &["_unstack"]);

    let sorted = host(&[2, 3], NdArrayStorage::F32(vec![1.0, 3.0, 5.0, 2.0, 4.0, 6.0]));
    let query = host(&[2, 1], NdArrayStorage::F32(vec![2.0, 5.0]));
    let search = SearchSortedContract::new(&sorted, &query, "right", 1, 1, "scan", DType::Int32).unwrap();
    assert_eq!(search.out_shape, vec![2, 1]);
    assert!(SearchSortedContract::new(&sorted, &query, "bad", 1, 1, "scan", DType::Int32).is_err());

    let values = host(&[2, 3], NdArrayStorage::F32(vec![0.0, 1.0, 0.0, 2.0, 0.0, 0.0]));
    let fill = host(&[], NdArrayStorage::I32(vec![-1]));
    let nonzero = NonzeroContract::new(&values, 3, Some(&[-2, -1]), &[&fill, &fill], DType::Int32).unwrap();
    assert_eq!(nonzero.axes, vec![0, 1]);
    assert_eq!(nonzero.out_shape, vec![3]);

    let einsum = EinsumContract::new("ij,jk->ik", &[&[2, 2], &[2, 2]], EinsumOptimize::Auto, None, None).unwrap();
    let (shape, values) = einsum.execute_f64(&[
        (&[2, 2], &[1.0, 2.0, 3.0, 4.0]),
        (&[2, 2], &[5.0, 6.0, 7.0, 8.0]),
    ]).unwrap();
    assert_eq!(shape, vec![2, 2]);
    assert_eq!(values, vec![19.0, 22.0, 43.0, 50.0]);
}
