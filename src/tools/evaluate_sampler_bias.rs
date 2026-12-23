//! Port of `jax/tools/evaluate_sampler_bias.py` (empirical sampler bias metrics).

use indexmap::IndexMap;

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

/// Computes mean, variance, and max absolute deviation from a uniform `[0, 1)` sample.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BiasStats {
    pub mean: f64,
    pub variance: f64,
    pub mean_error: f64,
    pub var_error: f64,
}

pub fn uniform_bias_stats(samples: &[f64]) -> BiasStats {
    if samples.is_empty() {
        return BiasStats {
            mean: 0.0,
            variance: 0.0,
            mean_error: 0.5,
            var_error: 1.0 / 12.0,
        };
    }
    let n = samples.len() as f64;
    let mean = samples.iter().sum::<f64>() / n;
    let variance = samples.iter().map(|&x| (x - mean) * (x - mean)).sum::<f64>() / n;
    BiasStats {
        mean,
        variance,
        mean_error: (mean - 0.5).abs(),
        var_error: (variance - 1.0 / 12.0).abs(),
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum ParsedValue {
    Bool(bool),
    Int(i64),
    Float(f64),
    Text(String),
}

#[derive(Debug, Clone, PartialEq)]
pub struct QuantileResult {
    pub quantile: f64,
    pub empirical: f64,
    pub analytical: f64,
    pub abs_error: f64,
    pub rel_error: f64,
    pub std_error: f64,
    pub z_score: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EvaluationResult {
    pub sampler_name: String,
    pub kwargs: IndexMap<String, ParsedValue>,
    pub num_samples: usize,
    pub seed: u64,
    pub dtype: String,
    pub quantiles: Vec<f64>,
    pub results: Vec<QuantileResult>,
    pub max_abs_error: f64,
    pub max_rel_error: f64,
    pub max_z_score: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DistributionSpec {
    pub name: String,
    pub kwargs: IndexMap<String, ParsedValue>,
    pub discrete: bool,
}

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

pub const EVALUATE_SAMPLER_BIAS_PUBLIC_EXPORTS: &[&str] = &[
    "QuantileResult",
    "EvaluationResult",
    "parse_value_string",
    "parse_extra_kwargs",
    "get_scipy_distribution",
    "evaluate_bias",
    "format_table_output",
    "main",
];

pub fn has_evaluate_sampler_bias_export(name: &str) -> bool {
    EVALUATE_SAMPLER_BIAS_PUBLIC_EXPORTS.contains(&name)
}

pub fn parse_value_string(value: &str) -> ParsedValue {
    match value.to_ascii_lowercase().as_str() {
        "true" | "yes" => ParsedValue::Bool(true),
        "false" | "no" => ParsedValue::Bool(false),
        _ => value
            .parse::<i64>()
            .map(ParsedValue::Int)
            .or_else(|_| value.parse::<f64>().map(ParsedValue::Float))
            .unwrap_or_else(|_| ParsedValue::Text(value.to_owned())),
    }
}

pub fn parse_extra_kwargs(args: &[&str]) -> IndexMap<String, ParsedValue> {
    let mut kwargs = IndexMap::new();
    let mut index = 0;
    while index < args.len() {
        let arg = args[index];
        if let Some(arg) = arg.strip_prefix("--") {
            let (key, value) = if let Some((key, value)) = arg.split_once('=') {
                (key, value)
            } else if index + 1 < args.len() && !args[index + 1].starts_with("--") {
                index += 1;
                (arg, args[index])
            } else {
                (arg, "True")
            };
            kwargs.insert(key.to_owned(), parse_value_string(value));
        }
        index += 1;
    }
    kwargs
}

/// Build the source distribution descriptor without embedding SciPy.
pub fn get_scipy_distribution(
    sampler_name: &str,
    kwargs: &IndexMap<String, ParsedValue>,
) -> Result<DistributionSpec, CoreIrError> {
    let name = sampler_name.to_ascii_lowercase();
    let discrete = matches!(
        name.as_str(),
        "poisson" | "bernoulli" | "geometric" | "binomial"
    );
    let supported = matches!(
        name.as_str(),
        "gamma"
            | "normal"
            | "standard_normal"
            | "poisson"
            | "bernoulli"
            | "geometric"
            | "binomial"
            | "uniform"
            | "beta"
            | "exponential"
            | "cauchy"
            | "laplace"
            | "logistic"
            | "pareto"
            | "chisquare"
            | "chi2"
            | "gumbel"
            | "t"
            | "weibull_min"
            | "triangular"
            | "lognormal"
            | "rayleigh"
            | "wald"
            | "maxwell"
    );
    if !supported {
        return Err(value_error(format!(
            "Unknown or unsupported distribution for analytical quantiles: {sampler_name}"
        )));
    }
    Ok(DistributionSpec {
        name,
        kwargs: kwargs.clone(),
        discrete,
    })
}

/// Validate the source arguments, then leave random sampling/Scipy evaluation
/// to the provider boundary instead of emulating either runtime in Rust.
pub fn evaluate_bias(
    sampler_name: &str,
    kwargs: &IndexMap<String, ParsedValue>,
    num_samples: usize,
    seed: u64,
    dtype: &str,
    quantiles: &[f64],
) -> Result<EvaluationResult, CoreIrError> {
    let _distribution = get_scipy_distribution(sampler_name, kwargs)?;
    if num_samples == 0 {
        return Err(value_error("num_samples must be positive"));
    }
    if quantiles
        .iter()
        .any(|quantile| !quantile.is_finite() || !(0.0..=1.0).contains(quantile))
    {
        return Err(value_error("quantiles must be in [0, 1]"));
    }
    let _ = (seed, dtype);
    Err(CoreIrError::UnsupportedProvider {
        operation: "jax.tools.evaluate_sampler_bias sampling/Scipy evaluation",
    })
}

pub fn format_table_output(data: &EvaluationResult) -> String {
    let mut output = format!(
        "================================================================================\nSampler Bias Evaluation: jax.random.{}\n  Arguments: {:?}\n  Num Samples: {} | Seed: {} | Dtype: {}\n================================================================================\n",
        data.sampler_name, data.kwargs, data.num_samples, data.seed, data.dtype
    );
    output.push_str("Quantile | Empirical | Analytical | Abs Error | Rel Error | Std Error | Z-Score\n");
    for result in &data.results {
        output.push_str(&format!(
            "{:.4} | {:.6} | {:.6} | {:+.4e} | {:+.4e} | {:.4e} | {:+.2}\n",
            result.quantile,
            result.empirical,
            result.analytical,
            result.abs_error,
            result.rel_error,
            result.std_error,
            result.z_score,
        ));
    }
    output.push_str(&format!(
        "\nSummary:\n  Max Absolute Error: {:.4e}\n  Max Relative Error: {:.4}%\n  Max Z-Score:        {:.2}\n",
        data.max_abs_error,
        data.max_rel_error * 100.0,
        data.max_z_score,
    ));
    output
}
