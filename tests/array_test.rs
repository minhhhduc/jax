use jax::_src::array::{Array, dtype_to_pjrt_type, pjrt_type_to_dtype};
use jax::_src::dtypes::DType;
use jax::_src::ndarray_host::NdArrayValue;
use jaxlib::pjrt_buffer::PjrtBufferType;

#[test]
fn dtype_pjrt_round_trip() {
    let pairs = [
        (DType::Bool, PjrtBufferType::Pred),
        (DType::Int8, PjrtBufferType::S8),
        (DType::Int32, PjrtBufferType::S32),
        (DType::Int64, PjrtBufferType::S64),
        (DType::Uint8, PjrtBufferType::U8),
        (DType::Bfloat16, PjrtBufferType::Bf16),
        (DType::Float16, PjrtBufferType::F16),
        (DType::Float32, PjrtBufferType::F32),
        (DType::Float64, PjrtBufferType::F64),
        (DType::Complex64, PjrtBufferType::C64),
        (DType::Complex128, PjrtBufferType::C128),
    ];
    for (dtype, pjrt) in pairs {
        assert_eq!(dtype_to_pjrt_type(dtype), Some(pjrt));
        assert_eq!(pjrt_type_to_dtype(pjrt), Some(dtype));
    }
}

#[test]
fn host_backed_array_metadata_and_aval() {
    let host = NdArrayValue::from_vec_f32(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        .reshape(&[2, 3])
        .unwrap();
    let arr = Array::from_host(host);
    assert_eq!(arr.shape(), &[2, 3]);
    assert_eq!(arr.dtype(), DType::Float32);
    assert_eq!(arr.ndim(), 2);
    assert_eq!(arr.size(), 6);
    assert!(!arr.is_on_device());
    assert!(arr.as_host().is_some());
    assert!(arr.as_buffer().is_none());
    assert!(arr.device().unwrap().is_none());
    assert!(!arr.is_deleted().unwrap());
    arr.delete().unwrap();

    let cmp = arr.aval().comparison().unwrap();
    assert_eq!(cmp.dtype, DType::Float32);
    assert_eq!(cmp.shape.len(), 2);
}

#[test]
fn array_frontend_metadata_and_ready_contract() {
    let scalar = Array::from_host(NdArrayValue::from_vec_f32(vec![1.0]).reshape(&[]).unwrap());
    assert_eq!(scalar.len().unwrap_err().to_string(), "len() of unsized object");

    let array = Array::from_host(
        NdArrayValue::from_vec_f32(vec![1.0, 2.0, 3.0, 4.0])
            .reshape(&[2, 2])
            .unwrap(),
    );
    assert_eq!(array.len().unwrap(), 2);
    assert_eq!(array.nbytes().unwrap(), 16);
    assert!(!array.committed());
    assert!(array.is_fully_addressable().unwrap());
    assert!(array.is_fully_replicated());
    array.block_until_ready().unwrap();
}
