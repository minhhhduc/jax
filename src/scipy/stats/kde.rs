//! Port of `jax/_src/scipy/stats/kde.py` (`GaussianKde` for 1-D datasets).

use std::f64::consts::PI;

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

/// Bandwidth selection method matching `scipy.stats.gaussian_kde`.
#[derive(Clone, Copy, Debug)]
pub enum BwMethod {
    Scott,
    Silverman,
    Scalar(f64),
}

/// 1-D Gaussian Kernel Density Estimator matching `jax.scipy.stats.gaussian_kde`.
#[derive(Clone, Debug)]
pub struct GaussianKde {
    pub dataset: Vec<f64>,
    pub weights: Vec<f64>,
    pub neff: f64,
    pub variance: f64,
}

impl GaussianKde {
    /// Construct a 1-D [`GaussianKde`] from `dataset` and optional `weights`.
    pub fn new(
        dataset: Vec<f64>,
        bw_method: Option<BwMethod>,
        weights: Option<Vec<f64>>,
    ) -> Result<Self, CoreIrError> {
        let n = dataset.len();
        if n <= 1 {
            return Err(value_error("`dataset` input should have multiple elements."));
        }
        let weights = match weights {
            None => vec![1.0 / n as f64; n],
            Some(mut w) => {
                if w.len() != n {
                    return Err(value_error("`weights` input should be of length n"));
                }
                let sum: f64 = w.iter().sum();
                if sum <= 0.0 || !sum.is_finite() {
                    return Err(value_error("`weights` must have a positive finite sum"));
                }
                for wi in &mut w {
                    *wi /= sum;
                }
                w
            }
        };
        let neff = 1.0 / weights.iter().map(|w| w * w).sum::<f64>();
        let d = 1.0;
        let factor = match bw_method.unwrap_or(BwMethod::Scott) {
            BwMethod::Scott => neff.powf(-1.0 / (d + 4.0)),
            BwMethod::Silverman => (neff * (d + 2.0) / 4.0).powf(-1.0 / (d + 4.0)),
            BwMethod::Scalar(f) => f,
        };
        let mean: f64 = dataset.iter().zip(weights.iter()).map(|(x, w)| x * w).sum();
        let data_var_unnorm: f64 = dataset
            .iter()
            .zip(weights.iter())
            .map(|(x, w)| w * (x - mean) * (x - mean))
            .sum();
        let denom = 1.0 - weights.iter().map(|w| w * w).sum::<f64>();
        let data_var = data_var_unnorm / denom;
        let variance = data_var * factor * factor;
        if variance <= 0.0 || !variance.is_finite() {
            return Err(value_error("computed KDE variance must be positive and finite"));
        }
        Ok(Self {
            dataset,
            weights,
            neff,
            variance,
        })
    }

    /// Evaluate the log density at each point in `points`.
    pub fn logpdf(&self, points: &[f64]) -> Vec<f64> {
        let norm_const = -0.5 * (2.0 * PI * self.variance).ln();
        points
            .iter()
            .map(|&p| {
                let mut log_terms = Vec::with_capacity(self.dataset.len());
                let mut max_term = f64::NEG_INFINITY;
                for (&x, &w) in self.dataset.iter().zip(self.weights.iter()) {
                    let diff = p - x;
                    let term = w.ln() - 0.5 * diff * diff / self.variance + norm_const;
                    if term > max_term {
                        max_term = term;
                    }
                    log_terms.push(term);
                }
                let sum_exp: f64 = log_terms.iter().map(|t| (t - max_term).exp()).sum();
                max_term + sum_exp.ln()
            })
            .collect()
    }

    /// Evaluate the density at each point in `points`.
    pub fn pdf(&self, points: &[f64]) -> Vec<f64> {
        self.logpdf(points).into_iter().map(f64::exp).collect()
    }

    /// Alias for [`Self::pdf`] matching `gaussian_kde.evaluate`.
    pub fn evaluate(&self, points: &[f64]) -> Vec<f64> {
        self.pdf(points)
    }
}
