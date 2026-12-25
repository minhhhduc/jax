//! JAX example_libraries 0.12.1, including behavior before a layer is applied.
use jax::example_libraries::{optimizers as opt, stax};

#[test]
fn sm3_accumulates_squared_gradients_on_vector() {
    let solver = opt::sm3(1.0, 0.0).unwrap();
    let state = solver.init(&[vec![0., 0.]]);
    let first = solver.update(0, &[vec![3., 0.]], &state).unwrap();
    assert_eq!(solver.params(&first), [vec![-1., 0.]]);
    let second = solver.update(1, &[vec![4., -1.]], &first).unwrap();
    // sqrt(3^2 + 4^2) = 5. A zero initial accumulator leaves the second coordinate unchanged at step 0.
    assert_eq!(solver.params(&second), [vec![-1.8, 1.]]);
}

#[test]
fn clipping_at_zero_uses_strict_less_than() {
    assert!(opt::clip_grads(&[0.], 0.)[0].is_nan());
}
#[test]
fn clipping_above_and_below_threshold() {
    assert_eq!(opt::clip_grads(&[3., 4.], 10.), [3., 4.]);
    assert_eq!(opt::clip_grads(&[3., 4.], 2.5), [1.5, 2.]);
}
#[test]
fn piecewise_schedule_counts_strictly_passed_boundaries() {
    let schedule = opt::piecewise_constant(&[1, 1, 4], &[1., 2., 3., 4.]).unwrap();
    assert_eq!(
        [0, 1, 2, 4, 5].map(|i| schedule.at(i)),
        [1., 1., 3., 3., 4.]
    );
}
#[test]
fn relu_preserves_nan() {
    assert!(stax::relu(&[f64::NAN])[0].is_nan());
}
#[test]
fn softmax_invariant_to_large_common_offset() {
    assert_eq!(stax::softmax(&[1e20, 1e20]), [0.5, 0.5]);
}
#[test]
fn log_softmax_subtracts_max_before_log_sum() {
    assert_eq!(
        stax::log_softmax(&[1e20, 1e20]),
        [-std::f64::consts::LN_2; 2]
    );
}
#[test]
fn construct_dense_with_zero_outputs() {
    stax::Dense(0).unwrap();
}
#[test]
fn construct_empty_fanout() {
    stax::fan_out(0).unwrap();
}
#[test]
fn construct_dropout_zero_keep_probability() {
    stax::Dropout(0., "test").unwrap();
}
#[test]
fn construct_dropout_defers_rate_handling_until_apply() {
    stax::Dropout(1.5, "train").unwrap();
}
