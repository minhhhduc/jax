//! Port of `jax/tools/evaluate_sampler_bias.py` (empirical sampler bias metrics).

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
use indexmap::IndexMap;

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
