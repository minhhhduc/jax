use jax::_src::dtypes::DType;
use jax::_src::flatten_util::ravel_list;
use jax::_src::ndarray_host::{NdArrayValue, NdArrayStorage};

#[test]
fn ravel_and_unravel_empty_and_same_dtype_leaves() {
    let (empty, unravel_empty) = ravel_list(&[]).unwrap();
    assert_eq!(empty.shape(), &[0]);
    assert_eq!(empty.dtype(), DType::Float32);
    assert!(unravel_empty.unravel(&empty).unwrap().is_empty());

    let a = NdArrayValue::from_vec_f32(vec![1.0, 2.0, 3.0, 4.0])
        .reshape(&[2, 2])
        .unwrap();
    let b = NdArrayValue::from_vec_f32(vec![5.0, 6.0]);
    let (flat, unravel) = ravel_list(&[a.clone(), b.clone()]).unwrap();
    assert_eq!(flat.shape(), &[6]);
    assert_eq!(flat.dtype(), DType::Float32);
    let back = unravel.unravel(&flat).unwrap();
    assert_eq!(back.len(), 2);
    assert_eq!(back[0].shape(), &[2, 2]);
    assert_eq!(back[0].storage(), a.storage());
    assert_eq!(back[1].storage(), b.storage());
}

#[test]
fn ravel_promotes_mixed_dtypes_and_checks_unravel_dtype() {
    let a = NdArrayValue::from_storage(vec![2], NdArrayStorage::I32(vec![1, 2])).unwrap();
    let b = NdArrayValue::from_vec_f64(vec![3.5]);
    let (flat, unravel) = ravel_list(&[a.clone(), b.clone()]).unwrap();
    assert_eq!(flat.shape(), &[3]);
    assert_eq!(flat.dtype(), DType::Float64);

    let wrong = NdArrayValue::from_vec_f32(vec![1.0, 2.0, 3.5]);
    assert!(unravel.unravel(&wrong).is_err());

    let back = unravel.unravel(&flat).unwrap();
    assert_eq!(back[0].dtype(), DType::Int32);
    assert_eq!(back[0].storage(), a.storage());
    assert_eq!(back[1].dtype(), DType::Float64);
    assert_eq!(back[1].storage(), b.storage());
}
