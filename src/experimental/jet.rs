//! Port of `jax/experimental/jet.py` (truncated Taylor series propagation).

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JetOrder {
    pub order: usize,
}

/// Computes `x + y` for Taylor series `(primals, series)`.
pub fn jet_add(x: (f64, &[f64]), y: (f64, &[f64])) -> (f64, Vec<f64>) {
    let series = x.1.iter().zip(y.1.iter()).map(|(a, b)| a + b).collect();
    (x.0 + y.0, series)
}

/// Computes `x * y` via Leibniz rule for Taylor coefficients up to `x.1.len()`.
pub fn jet_mul(x: (f64, &[f64]), y: (f64, &[f64])) -> (f64, Vec<f64>) {
    let k = x.1.len().min(y.1.len());
    let mut series = Vec::with_capacity(k);
    for n in 1..=k {
        let mut c = 0.0;
        let mut binom = 1.0_f64;
        for j in 0..=n {
            let xj = if j == 0 { x.0 } else { x.1[j - 1] };
            let ynj = if n - j == 0 { y.0 } else { y.1[n - j - 1] };
            c += binom * xj * ynj;
            binom = binom * (n - j) as f64 / (j + 1) as f64;
        }
        series.push(c);
    }
    (x.0 * y.0, series)
}

/// Computes `exp(x)` for Taylor series up to order `x.1.len()`.
pub fn jet_exp(x: (f64, &[f64])) -> (f64, Vec<f64>) {
    let p0 = x.0.exp();
    let k = x.1.len();
    let mut series = Vec::with_capacity(k);
    for n in 1..=k {
        let mut acc = 0.0;
        let mut binom = 1.0_f64;
        for j in 0..n {
            let fj = if j == 0 { p0 } else { series[j - 1] };
            acc += binom * fj * x.1[n - 1 - j];
            if j + 1 < n {
                binom = binom * (n - 1 - j) as f64 / (j + 1) as f64;
            }
        }
        series.push(acc);
    }
    (p0, series)
}
