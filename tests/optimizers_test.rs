//! Port of core cases from `jax/tests/optimizers_test.py`.
use jax::example_libraries::optimizers::{
    clip_grads, cosine_decay, exponential_decay, l2_norm, AdamState, MomentumState,
};

#[test]
fn optimizers_and_schedules_round_trip() {
    assert!((l2_norm(&[3.0, 4.0]) - 5.0).abs() < 1e-12);
    assert!((l2_norm(&clip_grads(&[3.0, 4.0], 1.0)) - 1.0).abs() < 1e-12);
    let mut adam = AdamState::init(vec![1.0]);
    adam.update(&[2.0], 0.1, 0.9, 0.999, 1e-8);
    assert!(adam.params[0] < 1.0);
    let mut mom = MomentumState::init(vec![1.0]);
    mom.update(&[2.0], 0.1, 0.9);
    assert!(mom.params[0] < 1.0);
    assert!((exponential_decay(1.0, 10.0, 0.5, 10.0) - 0.5).abs() < 1e-12);
    assert!((cosine_decay(1.0, 10.0, 0.0, 10.0)).abs() < 1e-12);
}
