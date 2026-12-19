//! Port of `jax/_src/numpy/polynomial.py` (1-D polynomial arithmetic).
//!
//! Coefficients follow NumPy's descending-power order (`p[0]*x^(n-1) + ... + p[n-1]`).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn trim_zeros(p: &[f64]) -> Vec<f64> {
    let start = p.iter().position(|&c| c != 0.0).unwrap_or(p.len());
    if start == p.len() {
        vec![0.0]
    } else {
        p[start..].to_vec()
    }
}

/// Evaluate polynomial `p` at `x` using Horner's method (`jax.numpy.polyval`).
pub fn polyval(p: &[f64], x: f64) -> f64 {
    p.iter().fold(0.0, |acc, &c| acc * x + c)
}

/// Add two polynomials (`jax.numpy.polyadd`).
pub fn polyadd(a1: &[f64], a2: &[f64]) -> Vec<f64> {
    let n = a1.len().max(a2.len());
    let mut out = vec![0.0; n];
    for (i, &c) in a1.iter().enumerate() {
        out[n - a1.len() + i] += c;
    }
    for (i, &c) in a2.iter().enumerate() {
        out[n - a2.len() + i] += c;
    }
    trim_zeros(&out)
}

/// Subtract two polynomials (`jax.numpy.polysub`).
pub fn polysub(a1: &[f64], a2: &[f64]) -> Vec<f64> {
    let neg: Vec<f64> = a2.iter().map(|&c| -c).collect();
    polyadd(a1, &neg)
}

/// Multiply two polynomials (`jax.numpy.polymul`).
pub fn polymul(a1: &[f64], a2: &[f64]) -> Vec<f64> {
    if a1.is_empty() || a2.is_empty() {
        return vec![0.0];
    }
    let mut out = vec![0.0; a1.len() + a2.len() - 1];
    for (i, &c1) in a1.iter().enumerate() {
        for (j, &c2) in a2.iter().enumerate() {
            out[i + j] += c1 * c2;
        }
    }
    trim_zeros(&out)
}

/// Differentiate polynomial `p` `m` times (`jax.numpy.polyder`).
pub fn polyder(p: &[f64], m: usize) -> Vec<f64> {
    let mut cur = p.to_vec();
    for _ in 0..m {
        if cur.len() <= 1 {
            return vec![0.0];
        }
        let deg = cur.len() - 1;
        cur = cur
            .iter()
            .take(deg)
            .enumerate()
            .map(|(i, &c)| c * (deg - i) as f64)
            .collect();
    }
    trim_zeros(&cur)
}

/// Integrate polynomial `p` `m` times with constant `k` (`jax.numpy.polyint`).
pub fn polyint(p: &[f64], m: usize, k: f64) -> Result<Vec<f64>, CoreIrError> {
    if m == 0 {
        return Ok(p.to_vec());
    }
    let mut cur = p.to_vec();
    for _ in 0..m {
        let n = cur.len();
        let mut next = Vec::with_capacity(n + 1);
        for (i, &c) in cur.iter().enumerate() {
            let pow = (n - i) as f64;
            if pow == 0.0 {
                return Err(value_error("division by zero in polyint"));
            }
            next.push(c / pow);
        }
        next.push(k);
        cur = next;
    }
    Ok(cur)
}

/// Real roots of quadratic `a*x^2 + b*x + c = 0`, sorted ascending.
pub fn roots_quadratic(a: f64, b: f64, c: f64) -> Vec<f64> {
    if a == 0.0 {
        return if b == 0.0 { vec![] } else { vec![-c / b] };
    }
    let disc = b * b - 4.0 * a * c;
    if disc < 0.0 {
        vec![]
    } else if disc == 0.0 {
        vec![-b / (2.0 * a)]
    } else {
        let s = disc.sqrt();
        let mut r = vec![(-b - s) / (2.0 * a), (-b + s) / (2.0 * a)];
        r.sort_by(|x, y| x.total_cmp(y));
        r
    }
}

/// Polynomial long division returning `(quotient, remainder)` in descending-power order.
pub fn polydiv(u: &[f64], v: &[f64]) -> Result<(Vec<f64>, Vec<f64>), CoreIrError> {
    let v = trim_zeros(v);
    if v.len() == 1 && v[0] == 0.0 {
        return Err(value_error("division by zero polynomial"));
    }
    let mut rem = trim_zeros(u);
    let v_deg = v.len() - 1;
    if rem.len() < v.len() {
        return Ok((vec![0.0], rem));
    }
    let q_len = rem.len() - v_deg;
    let mut q = vec![0.0; q_len];
    for i in 0..q_len {
        let coef = rem[i] / v[0];
        q[i] = coef;
        for j in 0..v.len() {
            rem[i + j] -= coef * v[j];
        }
    }
    Ok((trim_zeros(&q), trim_zeros(&rem)))
}
