use std::any::Any;

use jax::_src::core::CoreIrValue;
use jax::_src::dtypes::DType;
use jax::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
use jax::_src::numpy::array_api_metadata::{
    ARRAY_API_VERSION, CapabilityValue, array_namespace_info, check_api_version,
};
use jax::_src::numpy::window_functions::{bartlett, blackman, hamming, hanning, kaiser};
use jax::_src::state::utils::eval_bitcast_shape;

fn data(value: &CoreIrValue) -> Vec<f32> {
    let h = (&**value as &dyn Any).downcast_ref::<NdArrayValue>().unwrap();
    match h.storage() {
        NdArrayStorage::F32(v) => v.clone(),
        other => panic!("expected f32 storage, got {other:?}"),
    }
}

#[test]
fn window_functions_match_upstream_examples_and_symmetry() {
    let bm = data(&blackman(4).unwrap());
    assert_eq!(bm[0], 0.0);
    assert_eq!(bm[3], 0.0);
    assert!((bm[1] - 0.63).abs() < 0.01, "{bm:?}");
    assert_eq!(bm[1], bm[2]);

    let bt = data(&bartlett(4).unwrap());
    assert_eq!(bt[0], 0.0);
    assert_eq!(bt[3], 0.0);
    assert!((bt[1] - 2.0 / 3.0).abs() < 1e-5, "{bt:?}");

    let hm = data(&hamming(4).unwrap());
    assert!((hm[0] - 0.08).abs() < 1e-5);
    assert!((hm[1] - 0.77).abs() < 1e-5);
    assert_eq!(hm[0], hm[3]);

    let hn = data(&hanning(4).unwrap());
    assert_eq!(hn[0], 0.0);
    assert!((hn[1] - 0.75).abs() < 1e-5);
    assert_eq!(hn[1], hn[2]);

    let ks = data(&kaiser(4, 1.5).unwrap());
    assert!((ks[0] - 0.61).abs() < 0.01, "{ks:?}");
    assert!((ks[1] - 0.95).abs() < 0.01, "{ks:?}");

    assert_eq!(data(&hanning(1).unwrap()), vec![1.0]);
    assert_eq!(data(&blackman(0).unwrap()), Vec::<f32>::new());
    assert!(bartlett(-1).is_err());
}

#[test]
fn window_functions_preserve_odd_length_mirror_contract() {
    let blackman_values = data(&blackman(5).unwrap());
    assert_eq!(blackman_values[1], blackman_values[3]);
    assert_eq!(blackman_values[2], 1.0);

    let hamming_values = data(&hamming(5).unwrap());
    assert_eq!(hamming_values[1], hamming_values[3]);
    assert_eq!(hamming_values[0], hamming_values[4]);
}

#[test]
fn array_api_metadata_and_state_bitcast_shape() {
    assert!(check_api_version(None).is_ok());
    assert!(check_api_version(Some(ARRAY_API_VERSION)).is_ok());
    assert!(check_api_version(Some("1999.01")).is_err());

    let info = array_namespace_info();
    assert_eq!(info.default_device(), None);
    assert_eq!(
        info.capabilities().get("max dimensions"),
        Some(&CapabilityValue::Int(64))
    );
    assert_eq!(info.dtypes(false).len(), 9);
    assert_eq!(info.dtypes(true).len(), 13);
    assert_eq!(
        info.dtypes_by_kind(false, Some(&["integral"]))
            .unwrap()
            .len(),
        6
    );
    assert!(info.dtypes_by_kind(false, Some(&["missing"])).is_err());
    assert_eq!(info.default_dtypes(false)["real floating"], DType::Float32);
    assert_eq!(info.default_dtypes(true)["real floating"], DType::Float64);

    assert_eq!(
        eval_bitcast_shape(&[4, 8], DType::Float32, DType::Int16).unwrap(),
        vec![8, 8]
    );
    assert_eq!(
        eval_bitcast_shape(&[4, 8], DType::Float32, DType::Float64).unwrap(),
        vec![2, 8]
    );
    assert!(eval_bitcast_shape(&[4], DType::Float32, DType::Int16).is_err());
    assert!(eval_bitcast_shape(&[3, 8], DType::Float32, DType::Float64).is_err());
}
