use jax::_src::host_array::{HostArray, HostStorage};
use jax::{Array, block_until_ready, device_get};

#[test]
fn host_array_api_helpers_work_without_backend() {
    let host = HostArray::from_vec_f32(vec![2.0, 4.0, 6.0]);
    let arr = Array::from_host(host);
    block_until_ready(&arr).unwrap();
    let back = device_get(&arr).unwrap();
    assert_eq!(back.storage(), &HostStorage::F32(vec![2.0, 4.0, 6.0]));
}
