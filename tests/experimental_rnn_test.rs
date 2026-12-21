//! Port of core cases from `jax/tests/experimental_rnn_test.py`.
use jax::experimental::rnn::{
    get_num_params_in_lstm, gru_cell, lstm_cell, lstm_weight_layout, swap_lstm_gates,
    LstmWeightKind,
};

#[test]
fn lstm_and_gru_step_shapes_and_values() {
    let (h, c) = lstm_cell(&[0.0, 0.0], &[0.0, 0.0], &[1.0, -1.0], &[0.0, 0.0], &[0.5, 0.5]);
    assert_eq!(h.len(), 2);
    assert_eq!(c.len(), 2);
    assert!(c[0] > c[1]);
    let g = gru_cell(&[0.0, 0.0], &[1.0, -1.0], &[0.0, 0.0]);
    assert!(g[0] > 0.0 && g[1] < 0.0);
}

#[test]
fn lstm_weight_layout_matches_cudnn_frontend_contract() {
    let blocks = lstm_weight_layout(3, 2, 2, true).unwrap();
    assert_eq!(blocks.len(), 16);
    assert_eq!(blocks[0].kind, LstmWeightKind::Wih);
    assert_eq!(blocks[0].shape, vec![8, 3]);
    assert_eq!(blocks[2].shape, vec![8, 3]);
    assert_eq!(blocks[4].shape, vec![8, 4]);
    assert_eq!(blocks[8].kind, LstmWeightKind::Bih);
    assert_eq!(blocks[8].shape, vec![8]);
    assert_eq!(blocks.last().unwrap().offset + blocks.last().unwrap().len,
               get_num_params_in_lstm(3, 2, 2, true).unwrap());

    let mut weights: Vec<usize> = (0..20).collect();
    let original = weights.clone();
    swap_lstm_gates(&mut weights, 2, 1, 1, false).unwrap();
    assert_eq!(&weights[0..2], &original[0..2]);
    assert_eq!(&weights[4..6], &original[6..8]);
    assert_eq!(&weights[6..8], &original[4..6]);
    assert!(swap_lstm_gates(&mut weights[..19], 2, 1, 1, false).is_err());
    assert!(lstm_weight_layout(0, 1, 1, false).is_err());
}
