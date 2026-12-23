//! Port of `jax/_src/scipy/stats/kde.py`.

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

fn factorize(matrix: &[f64], dimension: usize) -> Result<(Vec<f64>, f64), CoreIrError> {
    let matrix = faer::Mat::from_fn(dimension, dimension, |row, column| {
        matrix[row * dimension + column]
    });
    let chol = matrix
        .llt(faer::Side::Lower)
        .map_err(|_| value_error("covariance matrix must be positive definite"))?;
    let l = chol.L();
    let log_det = 2.0
        * (0..dimension)
            .map(|index| l[(index, index)].ln())
            .sum::<f64>();
    let mut inverse = vec![0.0; dimension * dimension];
    use faer::linalg::solvers::Solve;
    for column in 0..dimension {
        let rhs = faer::Mat::from_fn(dimension, 1, |row, _| if row == column { 1.0 } else { 0.0 });
        let solved = chol.solve(&rhs);
        for row in 0..dimension {
            inverse[row * dimension + column] = solved[(row, 0)];
        }
    }
    Ok((inverse, log_det))
}

fn bandwidth_factor(neff: f64, dimension: usize, method: BwMethod) -> Result<f64, CoreIrError> {
    let factor = match method {
        BwMethod::Scott => neff.powf(-1.0 / (dimension as f64 + 4.0)),
        BwMethod::Silverman => {
            (neff * (dimension as f64 + 2.0) / 4.0).powf(-1.0 / (dimension as f64 + 4.0))
        }
        BwMethod::Scalar(value) => value,
    };
    if factor <= 0.0 || !factor.is_finite() {
        return Err(value_error("bandwidth factor must be positive and finite"));
    }
    Ok(factor)
}

/// Gaussian kernel density estimator matching `jax.scipy.stats.gaussian_kde`.
///
/// `dataset` is stored row-major with shape `(dimensions, samples)`. `new`
/// keeps the historical 1-D convenience API; `new_with_dimensions` accepts the
/// full source layout without introducing a provider/native dependency.
#[derive(Clone, Debug)]
pub struct GaussianKde {
    pub dataset: Vec<f64>,
    pub weights: Vec<f64>,
    pub neff: f64,
    pub variance: f64,
    pub dimensions: usize,
    pub samples: usize,
    pub covariance: Vec<f64>,
    pub inv_cov: Vec<f64>,
    log_det: f64,
}

impl GaussianKde {
    /// Construct a 1-D [`GaussianKde`] from `dataset` and optional `weights`.
    pub fn new(
        dataset: Vec<f64>,
        bw_method: Option<BwMethod>,
        weights: Option<Vec<f64>>,
    ) -> Result<Self, CoreIrError> {
        Self::new_with_dimensions(dataset, 1, bw_method, weights)
    }

    /// Construct a KDE from a `(dimensions, samples)` row-major dataset.
    pub fn new_with_dimensions(
        dataset: Vec<f64>,
        dimensions: usize,
        bw_method: Option<BwMethod>,
        weights: Option<Vec<f64>>,
    ) -> Result<Self, CoreIrError> {
        if dimensions == 0 || dataset.len() % dimensions != 0 {
            return Err(value_error("dataset must have shape (d, n) with d > 0"));
        }
        let samples = dataset.len() / dimensions;
        if samples <= 1 {
            return Err(value_error(
                "`dataset` input should have multiple elements.",
            ));
        }
        if dataset.iter().any(|value| !value.is_finite()) {
            return Err(value_error("dataset must contain finite real values"));
        }
        let mut weights = match weights {
            None => vec![1.0 / samples as f64; samples],
            Some(weights) => {
                if weights.len() != samples {
                    return Err(value_error("`weights` input should be of length n"));
                }
                weights
            }
        };
        if weights
            .iter()
            .any(|weight| *weight < 0.0 || !weight.is_finite())
        {
            return Err(value_error("weights must be nonnegative and finite"));
        }
        let sum = weights.iter().sum::<f64>();
        if sum <= 0.0 || !sum.is_finite() {
            return Err(value_error("weights must have a positive finite sum"));
        }
        for weight in &mut weights {
            *weight /= sum;
        }
        let neff = 1.0 / weights.iter().map(|weight| weight * weight).sum::<f64>();
        let factor = bandwidth_factor(neff, dimensions, bw_method.unwrap_or(BwMethod::Scott))?;

        let mut mean = vec![0.0; dimensions];
        for dimension in 0..dimensions {
            mean[dimension] = (0..samples)
                .map(|sample| dataset[dimension * samples + sample] * weights[sample])
                .sum();
        }
        let weight_square_sum = weights.iter().map(|weight| weight * weight).sum::<f64>();
        let denominator = 1.0 - weight_square_sum;
        if denominator <= 0.0 {
            return Err(value_error(
                "weights must describe more than one effective sample",
            ));
        }
        let mut data_covariance = vec![0.0; dimensions * dimensions];
        for row in 0..dimensions {
            for column in 0..dimensions {
                data_covariance[row * dimensions + column] = (0..samples)
                    .map(|sample| {
                        weights[sample]
                            * (dataset[row * samples + sample] - mean[row])
                            * (dataset[column * samples + sample] - mean[column])
                    })
                    .sum::<f64>()
                    / denominator;
            }
        }
        let covariance = data_covariance
            .into_iter()
            .map(|value| value * factor * factor)
            .collect::<Vec<_>>();
        let (inv_cov, log_det) = factorize(&covariance, dimensions)?;
        Ok(Self {
            variance: covariance[0],
            dataset,
            weights,
            neff,
            dimensions,
            samples,
            covariance,
            inv_cov,
            log_det,
        })
    }

    fn validate_points(&self, points: &[f64]) -> Result<(), CoreIrError> {
        if points.len() % self.dimensions != 0 {
            return Err(value_error(format!(
                "points have dimension {}, dataset has dimension {}",
                points.len() % self.dimensions,
                self.dimensions
            )));
        }
        if points.iter().any(|value| !value.is_finite()) {
            return Err(value_error("points must contain finite real values"));
        }
        Ok(())
    }

    /// Evaluate log density with source-shaped validation.
    pub fn try_logpdf(&self, points: &[f64]) -> Result<Vec<f64>, CoreIrError> {
        self.validate_points(points)?;
        let normalizer = -0.5 * (self.dimensions as f64 * (2.0 * PI).ln() + self.log_det);
        Ok(points
            .chunks_exact(self.dimensions)
            .map(|point| {
                let mut terms = Vec::with_capacity(self.samples);
                for sample in 0..self.samples {
                    let mut quadratic = 0.0;
                    for row in 0..self.dimensions {
                        let diff_row = point[row] - self.dataset[row * self.samples + sample];
                        for column in 0..self.dimensions {
                            let diff_column =
                                point[column] - self.dataset[column * self.samples + sample];
                            quadratic += diff_row
                                * self.inv_cov[row * self.dimensions + column]
                                * diff_column;
                        }
                    }
                    terms.push(self.weights[sample].ln() - 0.5 * quadratic + normalizer);
                }
                let max_term = terms.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                max_term
                    + terms
                        .iter()
                        .map(|term| (term - max_term).exp())
                        .sum::<f64>()
                        .ln()
            })
            .collect())
    }

    /// Evaluate log density; invalid point shapes return an empty result for
    /// compatibility with the historical infallible Rust convenience method.
    pub fn logpdf(&self, points: &[f64]) -> Vec<f64> {
        self.try_logpdf(points).unwrap_or_default()
    }

    pub fn try_pdf(&self, points: &[f64]) -> Result<Vec<f64>, CoreIrError> {
        Ok(self.try_logpdf(points)?.into_iter().map(f64::exp).collect())
    }

    /// Evaluate density; see [`Self::logpdf`] for the infallible convenience API.
    pub fn pdf(&self, points: &[f64]) -> Vec<f64> {
        self.try_pdf(points).unwrap_or_default()
    }

    /// Alias for [`Self::pdf`] matching `gaussian_kde.evaluate`.
    pub fn evaluate(&self, points: &[f64]) -> Vec<f64> {
        self.pdf(points)
    }

    /// Integrate this KDE against a Gaussian with the given mean and covariance.
    pub fn integrate_gaussian(&self, mean: &[f64], covariance: &[f64]) -> Result<f64, CoreIrError> {
        if mean.len() != self.dimensions || covariance.len() != self.dimensions * self.dimensions {
            return Err(value_error(
                "mean or covariance does not match KDE dimensions",
            ));
        }
        let combined = self
            .covariance
            .iter()
            .zip(covariance)
            .map(|(left, right)| left + right)
            .collect::<Vec<_>>();
        let (inverse, log_det) = factorize(&combined, self.dimensions)?;
        let normalizer = -0.5 * (self.dimensions as f64 * (2.0 * PI).ln() + log_det);
        Ok((0..self.samples)
            .map(|sample| {
                let mut quadratic = 0.0;
                for row in 0..self.dimensions {
                    let diff_row = self.dataset[row * self.samples + sample] - mean[row];
                    for column in 0..self.dimensions {
                        let diff_column =
                            self.dataset[column * self.samples + sample] - mean[column];
                        quadratic +=
                            diff_row * inverse[row * self.dimensions + column] * diff_column;
                    }
                }
                self.weights[sample] * (normalizer - 0.5 * quadratic).exp()
            })
            .sum())
    }

    /// Integrate a 1-D KDE over `[low, high]`.
    pub fn integrate_box_1d(&self, low: f64, high: f64) -> Result<f64, CoreIrError> {
        if self.dimensions != 1 {
            return Err(value_error("integrate_box_1d() only handles 1D pdfs"));
        }
        if !low.is_finite() || !high.is_finite() || low > high {
            return Err(value_error("integration limits must be finite and ordered"));
        }
        let sigma = self.variance.sqrt();
        let cdf = |value: f64, center: f64| {
            0.5 * (1.0 + statrs::function::erf::erf((value - center) / (sigma * 2.0f64.sqrt())))
        };
        Ok((0..self.samples)
            .map(|sample| {
                self.weights[sample]
                    * (cdf(high, self.dataset[sample]) - cdf(low, self.dataset[sample]))
            })
            .sum())
    }

    /// Integrate the product of two Gaussian KDEs.
    pub fn integrate_kde(&self, other: &Self) -> Result<f64, CoreIrError> {
        if self.dimensions != other.dimensions {
            return Err(value_error("KDEs are not the same dimensionality"));
        }
        let covariance = self
            .covariance
            .iter()
            .zip(&other.covariance)
            .map(|(left, right)| left + right)
            .collect::<Vec<_>>();
        let (inverse, log_det) = factorize(&covariance, self.dimensions)?;
        let normalizer = -0.5 * (self.dimensions as f64 * (2.0 * PI).ln() + log_det);
        let mut result = 0.0;
        for left in 0..self.samples {
            for right in 0..other.samples {
                let mut quadratic = 0.0;
                for row in 0..self.dimensions {
                    let diff_row = self.dataset[row * self.samples + left]
                        - other.dataset[row * other.samples + right];
                    for column in 0..self.dimensions {
                        let diff_column = self.dataset[column * self.samples + left]
                            - other.dataset[column * other.samples + right];
                        quadratic +=
                            diff_row * inverse[row * self.dimensions + column] * diff_column;
                    }
                }
                result += self.weights[left]
                    * other.weights[right]
                    * (normalizer - 0.5 * quadratic).exp();
            }
        }
        Ok(result)
    }

    pub fn integrate_box(&self) -> Result<f64, CoreIrError> {
        Err(value_error(
            "only 1D box integrations are supported; use `integrate_box_1d`",
        ))
    }

    pub fn set_bandwidth(&mut self, _bw_method: Option<BwMethod>) -> Result<(), CoreIrError> {
        Err(value_error(
            "dynamically changing the bandwidth method is not supported",
        ))
    }
}
