//! Python-free port of `examples/jax_cpp/prog.py` for the Rust/JAX boundary.

use ndarray::Array2;
use jax::_src::core::{CoreIrError, SourceError, SourceErrorClass};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

/// Evaluate `jnp.dot(x, y) / z` for the 2-D tensors used by the C++ example.
pub fn apply(
    x: &[f64],
    x_shape: (usize, usize),
    y: &[f64],
    y_shape: (usize, usize),
    z: f64,
) -> Result<Vec<f64>, CoreIrError> {
    if z == 0.0 {
        return Err(value_error("division by zero in jax_cpp example"));
    }
    if x.len() != x_shape.0 * x_shape.1 || y.len() != y_shape.0 * y_shape.1 {
        return Err(value_error("jax_cpp example data does not match its shape"));
    }
    if x_shape.1 != y_shape.0 {
        return Err(value_error("jax_cpp example dot dimensions do not match"));
    }
    let x = Array2::from_shape_vec(x_shape, x.to_vec())
        .map_err(|_| value_error("invalid x shape"))?;
    let y = Array2::from_shape_vec(y_shape, y.to_vec())
        .map_err(|_| value_error("invalid y shape"))?;
    Ok((x.dot(&y) / z).into_raw_vec_and_offset().0)
}

fn main() {
    let result = apply(&[1.0, 2.0], (1, 2), &[3.0, 4.0], (2, 1), 2.0)
        .expect("valid jax_cpp example inputs");
    println!("jax_cpp: {result:?}");
}
