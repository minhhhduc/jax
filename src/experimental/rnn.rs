//! Port of `jax/experimental/rnn.py` (LSTM & GRU cell forward steps).

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LstmConfig {
    pub hidden_size: usize,
    pub num_layers: usize,
    pub bidirectional: bool,
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// Single-step LSTM cell update given pre-activation gate vectors `(i, f, g, o)`
/// and previous cell state `c_prev`. Returns `(h_next, c_next)`.
pub fn lstm_cell(
    i_gate: &[f64],
    f_gate: &[f64],
    g_gate: &[f64],
    o_gate: &[f64],
    c_prev: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let n = c_prev.len();
    let mut c_next = Vec::with_capacity(n);
    let mut h_next = Vec::with_capacity(n);
    for k in 0..n {
        let i = sigmoid(i_gate[k]);
        let f = sigmoid(f_gate[k]);
        let g = g_gate[k].tanh();
        let o = sigmoid(o_gate[k]);
        let c = f * c_prev[k] + i * g;
        c_next.push(c);
        h_next.push(o * c.tanh());
    }
    (h_next, c_next)
}

/// Single-step GRU cell update given pre-activation update/candidate gates `(z, n)`
/// and previous hidden state `h_prev`.
pub fn gru_cell(z_gate: &[f64], n_gate: &[f64], h_prev: &[f64]) -> Vec<f64> {
    (0..h_prev.len())
        .map(|k| {
            let z = sigmoid(z_gate[k]);
            let n = n_gate[k].tanh();
            (1.0 - z) * n + z * h_prev[k]
        })
        .collect()
}
