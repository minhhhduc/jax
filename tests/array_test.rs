use jax::_src::array::{dtype_to_pjrt_type, pjrt_type_to_dtype};
use jax::_src::dtypes::DType;
#[path = "common/fixture.rs"]
mod fixture;
use jax::_src::api::{device_put, device_put_default};
use ndarray::{ArrayD, IxDyn};

fn host(name: &str) -> ArrayD<f32> {
    let x = &fixture::load_fixture()["numeric"][name]["inputs"]["x"];
    let shape: Vec<usize> = serde_json::from_value(x["shape"].clone()).unwrap();
    ArrayD::from_shape_vec(
        IxDyn(&shape),
        serde_json::from_value(x["values"].clone()).unwrap(),
    )
    .unwrap()
}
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
fn device_array_metadata_and_aval() {
    let source = host("default_array");
    let default = device_put_default(source.view()).unwrap();
    let device = default.device().unwrap().unwrap();
    let placed = device_put(&device.client(), &device, host("placed_array").view()).unwrap();
    for (name, arr) in [("default_array", default), ("placed_array", placed)] {
        let s = &fixture::load_fixture()["numeric"][name];
        arr.block_until_ready().unwrap();
        assert_eq!(arr.shape(), source.shape());
        assert_eq!(arr.dtype(), DType::Float32);
        assert_eq!(s["ndim"], arr.ndim());
        assert_eq!(s["size"], arr.size());
        assert_eq!(s["length"], arr.len().unwrap());
        assert_eq!(s["nbytes"], arr.nbytes().unwrap());
        assert_eq!(s["committed"], arr.committed());
        let public = jax::Array::from_core(std::sync::Arc::new(arr.clone())).unwrap();
        assert_eq!(s["committed"], public.committed());
        assert_eq!(
            s["committed"],
            device_put_default(&arr).unwrap().committed()
        );
        assert_eq!(s["addressable"], arr.is_fully_addressable().unwrap());
        assert_eq!(s["replicated"], arr.is_fully_replicated());
        assert!(arr.is_on_device() && arr.device().unwrap().is_some());
        assert_eq!(s["deleted"], arr.is_deleted().unwrap());
        arr.delete().unwrap();
        assert_eq!(s["after_delete"], arr.is_deleted().unwrap());
        let cmp = arr.aval().comparison().unwrap();
        assert_eq!(cmp.dtype, DType::Float32);
        assert_eq!(
            cmp.shape,
            source
                .shape()
                .iter()
                .copied()
                .map(num_bigint::BigInt::from)
                .collect::<Vec<_>>()
        );
    }
}

#[test]
fn array_frontend_metadata_and_ready_contract() {
    let scalar = device_put_default(host("scalar_len").view()).unwrap();
    let err = scalar.len().unwrap_err();
    let public = jax::Array::from_core(std::sync::Arc::new(scalar)).unwrap();
    assert_eq!(public.len().unwrap_err().source_class(), err.source_class());
    let gold = &fixture::load_fixture()["numeric"]["scalar_len"]["error"];
    assert_eq!(gold["message"], err.to_string());
    assert_eq!(gold["class"], format!("{:?}", err.source_class().unwrap()));
}
