//! Front-end helpers adopted from `jax._src.third_party.scipy.signal_helper`.

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn unavailable_window(window: &WindowSpec) -> CoreIrError {
    // shortcut: SciPy-only window families stay an explicit provider boundary;
    // add a native get_window provider before accepting them.
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::NotImplementedError,
        format!("scipy must be available to use window={window:?}"),
    ))
}

/// Rust representation of the source's array/string/tuple window input.
#[derive(Clone, Debug, PartialEq)]
pub enum WindowSpec {
    Named(String),
    Tuple(Vec<String>),
    Array { values: Vec<f64>, ndim: usize },
}

/// Parses `window` and `nperseg` using the source validation order.
pub fn _triage_segments(
    window: WindowSpec,
    nperseg: Option<usize>,
    input_length: usize,
    _dtype: DType,
) -> Result<(Vec<f64>, usize), CoreIrError> {
    match window {
        WindowSpec::Named(name) => {
            let nperseg = nperseg.unwrap_or(256).min(input_length);
            if name == "hann" {
                let values = if nperseg == 1 {
                    vec![1.0]
                } else {
                    (0..nperseg)
                        .map(|index| {
                            (std::f64::consts::PI * index as f64 / nperseg as f64)
                                .sin()
                                .powi(2)
                        })
                        .collect()
                };
                Ok((values, nperseg))
            } else {
                Err(unavailable_window(&WindowSpec::Named(name)))
            }
        }
        WindowSpec::Tuple(_) => Err(unavailable_window(&window)),
        WindowSpec::Array { values, ndim } => {
            if ndim != 1 {
                return Err(value_error("window must be 1-D"));
            }
            if input_length < values.len() {
                return Err(value_error("window is longer than input signal"));
            }
            let nperseg = nperseg.unwrap_or(values.len());
            if nperseg != values.len() {
                return Err(value_error(
                    "value specified for nperseg is different from length of window",
                ));
            }
            Ok((values, nperseg))
        }
    }
}

/// Bias of the median of a set of periodograms relative to the mean.
pub fn _median_bias(n: usize) -> f64 {
    let mut bias = 1.0;
    for ii in (2..n).step_by(2) {
        let ii = ii as f64;
        bias += 1.0 / (ii + 1.0) - 1.0 / ii;
    }
    bias
}

pub use crate::scipy::signal::*;
