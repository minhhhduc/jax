use std::sync::Arc;

use jax::_src::core::CoreIrValue;
use jax::_src::host_array::{HostArray, HostStorage};
use jax::_src::lax::{other, scaled_dot};

fn f32_scalar(value: f32) -> CoreIrValue {
    Arc::new(HostArray::from_vec_f32(vec![value])) as CoreIrValue
}

#[test]
fn lax_utility_contract_batch_preserves_stable_math_and_validation() {
    let result = other::logaddexp(&f32_scalar(1.0), &f32_scalar(2.0)).unwrap();
    let result = result
        .downcast_ref::<HostArray>()
        .expect("logaddexp should keep the host-array boundary");
    let HostStorage::F32(values) = result.storage() else {
        panic!("logaddexp should return f32 storage")
    };
    assert!((values[0] - 2.3132617).abs() < 1e-5);

    let dimensions = ((vec![1], vec![1]), (vec![0], vec![0]));
    assert!(scaled_dot::scaled_dot_validate_inputs(
        &[2, 4],
        &[2, 4],
        Some(&[2, 2]),
        Some(&[2, 2]),
        &dimensions,
    )
    .is_ok());
    let error = scaled_dot::scaled_dot_validate_inputs(
        &[2, 3],
        &[2, 4],
        Some(&[2, 3]),
        Some(&[2, 4]),
        &dimensions,
    )
    .unwrap_err();
    assert!(error.to_string().contains("contracting dim"));
}
