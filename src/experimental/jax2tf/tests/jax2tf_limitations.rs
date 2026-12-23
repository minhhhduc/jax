//! jax2tf primitive limitation policy contracts.

use crate::_src::core::CoreIrError;

use super::flax_models::{unsupported, value_error};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Mode { Eager, Graph, Compiled }

#[derive(Clone, Debug, PartialEq)]
pub struct Jax2TfLimitation {
    pub description: String,
    pub devices: Vec<String>,
    pub dtypes: Vec<String>,
    pub enabled: bool,
    pub modes: Vec<Mode>,
    pub skip_tf_run: bool,
    pub expect_tf_error: bool,
    pub skip_comparison: bool,
    pub custom_assert: bool,
    pub tolerance: Option<f64>,
}

impl Jax2TfLimitation {
    pub fn new(
        description: impl Into<String>,
        devices: impl IntoIterator<Item = impl Into<String>>,
        dtypes: impl IntoIterator<Item = impl Into<String>>,
        modes: impl IntoIterator<Item = Mode>,
        tolerance: Option<f64>,
    ) -> Result<Self, CoreIrError> {
        let modes: Vec<_> = modes.into_iter().collect();
        if modes.is_empty() {
            return Err(value_error("modes must include eager, graph, or compiled"));
        }
        Ok(Self {
            description: description.into(),
            devices: devices.into_iter().map(Into::into).collect(),
            dtypes: dtypes.into_iter().map(Into::into).collect(),
            enabled: true,
            modes,
            skip_tf_run: false,
            expect_tf_error: true,
            skip_comparison: false,
            custom_assert: false,
            tolerance,
        })
    }
}

pub fn custom_numeric(
    description: impl Into<String>,
    devices: impl IntoIterator<Item = impl Into<String>>,
    modes: impl IntoIterator<Item = Mode>,
    tolerance: Option<f64>,
) -> Result<Jax2TfLimitation, CoreIrError> {
    let mut limitation = Jax2TfLimitation::new(description, devices, std::iter::empty::<String>(), modes, tolerance)?;
    limitation.expect_tf_error = false;
    Ok(limitation)
}

pub fn get_max_tolerance(limitations: &[Jax2TfLimitation]) -> Option<f64> {
    limitations.iter().filter_map(|limitation| limitation.tolerance).reduce(f64::max)
}

pub fn limitations_for_group(group: &str) -> Result<Vec<Jax2TfLimitation>, CoreIrError> {
    let all = [Mode::Eager, Mode::Graph, Mode::Compiled];
    let limitation = match group {
        "asinh" => custom_numeric("custom numeric comparison", ["cpu"], all, Some(1e-13))?,
        "cholesky" => custom_numeric("custom numeric comparison", ["cpu", "gpu", "tpu"], all, Some(5e-5))?,
        "conv_general_dilated" => custom_numeric("custom numeric comparison", ["cpu", "gpu"], all, Some(1e-4))?,
        "fft" => custom_numeric("custom numeric comparison", ["cpu"], all, Some(3e-5))?,
        "max" | "min" => {
            let mut item = custom_numeric("TF and JAX use different values of the compiler flag xla_cpu_enable_fast_min_max compiler flag", ["cpu"], all, None)?;
            item.custom_assert = true;
            item
        }
        _ => return Ok(Vec::new()),
    };
    Ok(vec![limitation])
}

pub fn run_limitation_runtime() -> Result<(), CoreIrError> {
    Err(unsupported("jax2tf.tests.jax2tf_limitations TensorFlow comparison runtime"))
}
