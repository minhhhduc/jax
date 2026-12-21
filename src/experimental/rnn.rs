//! Port of `jax/experimental/rnn.py` (LSTM & GRU cell forward steps).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LstmConfig {
    pub hidden_size: usize,
    pub num_layers: usize,
    pub bidirectional: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LstmWeightKind {
    Wih,
    Whh,
    Bih,
    Bhh,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LstmWeightBlock {
    pub pseudo_layer: usize,
    pub kind: LstmWeightKind,
    pub shape: Vec<usize>,
    pub offset: usize,
    pub len: usize,
}

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn checked_product(shape: &[usize]) -> Result<usize, CoreIrError> {
    shape.iter().try_fold(1usize, |product, &dimension| {
        product
            .checked_mul(dimension)
            .ok_or_else(|| value_error("LSTM weight shape size overflows usize"))
    })
}

/// Return the flat cuDNN-compatible LSTM weight layout.
pub fn lstm_weight_layout(
    input_size: usize,
    hidden_size: usize,
    num_layers: usize,
    bidirectional: bool,
) -> Result<Vec<LstmWeightBlock>, CoreIrError> {
    if input_size == 0 || hidden_size == 0 || num_layers == 0 {
        return Err(value_error(
            "LSTM input_size, hidden_size, and num_layers must be positive",
        ));
    }
    let directions = if bidirectional { 2 } else { 1 };
    let gate_width = hidden_size
        .checked_mul(4)
        .ok_or_else(|| value_error("LSTM gate width overflows usize"))?;
    let pseudo_layers = num_layers
        .checked_mul(directions)
        .ok_or_else(|| value_error("LSTM pseudo-layer count overflows usize"))?;
    let mut blocks = Vec::with_capacity(pseudo_layers * 4);
    let mut offset = 0usize;
    let mut add_block = |pseudo_layer: usize,
                         kind: LstmWeightKind,
                         shape: Vec<usize>|
     -> Result<(), CoreIrError> {
        let len = checked_product(&shape)?;
        blocks.push(LstmWeightBlock {
            pseudo_layer,
            kind,
            shape,
            offset,
            len,
        });
        offset = offset
            .checked_add(len)
            .ok_or_else(|| value_error("LSTM parameter count overflows usize"))?;
        Ok(())
    };

    for pseudo_layer in 0..pseudo_layers {
        let input_width = if pseudo_layer == 0 || (bidirectional && pseudo_layer == 1) {
            input_size
        } else {
            directions
                .checked_mul(hidden_size)
                .ok_or_else(|| value_error("LSTM input width overflows usize"))?
        };
        add_block(
            pseudo_layer,
            LstmWeightKind::Wih,
            vec![gate_width, input_width],
        )?;
        add_block(
            pseudo_layer,
            LstmWeightKind::Whh,
            vec![gate_width, hidden_size],
        )?;
    }
    for pseudo_layer in 0..pseudo_layers {
        add_block(
            pseudo_layer,
            LstmWeightKind::Bih,
            vec![gate_width],
        )?;
        add_block(
            pseudo_layer,
            LstmWeightKind::Bhh,
            vec![gate_width],
        )?;
    }
    Ok(blocks)
}

pub fn get_num_params_in_lstm(
    input_size: usize,
    hidden_size: usize,
    num_layers: usize,
    bidirectional: bool,
) -> Result<usize, CoreIrError> {
    let blocks = lstm_weight_layout(input_size, hidden_size, num_layers, bidirectional)?;
    blocks.iter().try_fold(0usize, |total, block| {
        total
            .checked_add(block.len)
            .ok_or_else(|| value_error("LSTM parameter count overflows usize"))
    })
}

/// Swap the input and output gates in every packed LSTM weight block.
pub fn swap_lstm_gates<T: Clone>(
    weights: &mut [T],
    input_size: usize,
    hidden_size: usize,
    num_layers: usize,
    bidirectional: bool,
) -> Result<(), CoreIrError> {
    let blocks = lstm_weight_layout(input_size, hidden_size, num_layers, bidirectional)?;
    let expected = blocks.iter().try_fold(0usize, |total, block| {
        total
            .checked_add(block.len)
            .ok_or_else(|| value_error("LSTM parameter count overflows usize"))
    })?;
    if weights.len() != expected {
        return Err(value_error(format!(
            "LSTM weights has {} elements, expected {expected}",
            weights.len()
        )));
    }
    for block in blocks {
        let gate_len = block.len / 4;
        let original = weights[block.offset..block.offset + block.len].to_vec();
        for gate in 0..4 {
            let source_gate = match gate {
                2 => 3,
                3 => 2,
                _ => gate,
            };
            let target = gate * gate_len;
            let source = source_gate * gate_len;
            weights[block.offset + target..block.offset + target + gate_len]
                .clone_from_slice(&original[source..source + gate_len]);
        }
    }
    Ok(())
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
