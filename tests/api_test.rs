use jax::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
use jax::{Array, block_until_ready, device_get};

#[test]
fn ndarray_host_api_helpers_work_without_backend() {
    let host = NdArrayValue::from_vec_f32(vec![2.0, 4.0, 6.0]);
    let arr = Array::from_host(host);
    block_until_ready(&arr).unwrap();
    let back = device_get(&arr).unwrap();
    assert_eq!(back.storage(), &NdArrayStorage::F32(vec![2.0, 4.0, 6.0]));
}
