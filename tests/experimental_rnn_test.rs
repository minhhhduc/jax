//! Port of core cases from `jax/tests/experimental_rnn_test.py`.
use jax::experimental::rnn::{gru_cell, lstm_cell};

#[test]
fn lstm_and_gru_step_shapes_and_values() {
    let (h, c) = lstm_cell(&[0.0, 0.0], &[0.0, 0.0], &[1.0, -1.0], &[0.0, 0.0], &[0.5, 0.5]);
    assert_eq!(h.len(), 2);
    assert_eq!(c.len(), 2);
    assert!(c[0] > c[1]);
    let g = gru_cell(&[0.0, 0.0], &[1.0, -1.0], &[0.0, 0.0]);
    assert!(g[0] > 0.0 && g[1] < 0.0);
}
