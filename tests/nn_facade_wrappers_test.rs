use jax::nn::*;
use jax::_src::core::{CoreIrValue, SourceError};
use jax::_src::ndarray_host::{NdArrayValue, NdArrayStorage};

#[test]
fn attention_and_scaled_ops_work_for_array_and_core_value() {
    use std::sync::Arc;
    let q = jax::numpy::array([[1.0_f32, 0.0], [0.0, 1.0]]);
    let k = q.clone();
    let v = jax::numpy::array([[10.0_f32, 0.0], [0.0, 20.0]]);
    let attn = dot_product_attention(&q, &k, &v, true, Some(1.0));
    assert_eq!(attn.shape(), &[2, 2]);
    let vals = attn.as_f32_vec().unwrap();
    assert!((vals[0] - 10.0).abs() < 1e-5 && vals[1].abs() < 1e-5);
    assert!(vals[3] > vals[2]);

    let q_core: CoreIrValue = Arc::new(
        NdArrayValue::from_storage(vec![2, 2], NdArrayStorage::F32(vec![1.0, 0.0, 0.0, 1.0])).unwrap(),
    );
    let v_core: CoreIrValue = Arc::new(
        NdArrayValue::from_storage(vec![2, 2], NdArrayStorage::F32(vec![10.0, 0.0, 0.0, 20.0])).unwrap(),
    );
    let attn_core: Result<CoreIrValue, SourceError> =
        dot_product_attention(&q_core, &q_core, &v_core, true, Some(1.0));
    assert!(attn_core.is_ok());

    // scaled_dot_general with Array and CoreIrValue
    let lhs = jax::numpy::array([[1.0_f32, 2.0], [3.0, 4.0]]);
    let rhs = jax::numpy::array([[5.0_f32, 6.0], [7.0, 8.0]]);
    let dims = DotDimensionNumbers::new(vec![1], vec![0], vec![], vec![]);
    let sdg = scaled_dot_general(&lhs, &rhs, dims.clone(), None, None, None);
    assert_eq!(sdg.shape(), &[2, 2]);
    assert_eq!(sdg.as_f32_vec().unwrap(), vec![19.0, 22.0, 43.0, 50.0]);
    let sdg_core = scaled_dot_general(&q_core, &v_core, dims, None, None, None);
    assert!(sdg_core.is_ok());

    // scaled_matmul with Array and CoreIrValue
    let a = jax::numpy::reshape(jax::numpy::array([1.0_f32, 2.0, 3.0, 4.0]), &[1, 2, 2]);
    let b = jax::numpy::reshape(jax::numpy::array([1.0_f32, 0.0, 0.0, 1.0]), &[1, 2, 2]);
    let sa = jax::numpy::reshape(jax::numpy::array([2.0_f32, 2.0]), &[1, 2, 1]);
    let sb = jax::numpy::reshape(jax::numpy::array([1.0_f32, 1.0]), &[1, 2, 1]);
    let sm = scaled_matmul(&a, &b, &sa, &sb, None);
    assert_eq!(sm.shape(), &[1, 2, 2]);
    assert_eq!(sm.as_f32_vec().unwrap(), vec![2.0, 4.0, 6.0, 8.0]);
}
