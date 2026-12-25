//! Port of `jax/_src/numpy/polynomial.py` (1-D polynomial arithmetic).
//!
//! Coefficients follow NumPy's descending-power order (`p[0]*x^(n-1) + ... + p[n-1]`).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn type_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::TypeError, message))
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

/// Build coefficients for a polynomial from its roots (`jax.numpy.poly`).
///
/// Coefficients are returned in descending-power order.  As in NumPy, an
/// empty root sequence represents the constant polynomial one.
pub fn poly(roots: &[f64]) -> Vec<f64> {
    let mut coefficients = vec![1.0];
    for &root in roots {
        let mut next = vec![0.0; coefficients.len() + 1];
        for (index, &coefficient) in coefficients.iter().enumerate() {
            next[index] += coefficient;
            next[index + 1] -= coefficient * root;
        }
        coefficients = next;
    }
    coefficients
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
    out
}

/// Subtract two polynomials (`jax.numpy.polysub`).
pub fn polysub(a1: &[f64], a2: &[f64]) -> Vec<f64> {
    let neg: Vec<f64> = a2.iter().map(|&c| -c).collect();
    polyadd(a1, &neg)
}

/// Multiply two polynomials (`jax.numpy.polymul`).
pub fn polymul(a1: &[f64], a2: &[f64]) -> Vec<f64> {
    if a1.is_empty() || a2.is_empty() {
        return vec![0.0; a1.len().max(a2.len()).max(1)];
    }
    let mut out = vec![0.0; a1.len() + a2.len() - 1];
    for (i, &c1) in a1.iter().enumerate() {
        for (j, &c2) in a2.iter().enumerate() {
            out[i + j] += c1 * c2;
        }
    }
    out
}

/// Differentiate polynomial `p` `m` times (`jax.numpy.polyder`).
pub fn polyder(p: &[f64], m: usize) -> Vec<f64> {
    let mut cur = p.to_vec();
    for _ in 0..m {
        if cur.len() <= 1 {
            return Vec::new();
        }
        let deg = cur.len() - 1;
        cur = cur
            .iter()
            .take(deg)
            .enumerate()
            .map(|(i, &c)| c * (deg - i) as f64)
            .collect();
    }
    cur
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
    let mut rem = u.to_vec();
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
    Ok((q, rem))
}

/// Evaluates polynomial `p` (descending powers) at every point in `xs`.
pub fn polyval_slice(p: &[f64], xs: &[f64]) -> Vec<f64> {
    xs.iter().map(|&x| polyval(p, x)).collect()
}

/// Ordinary least-squares polynomial fit of degree `deg` in descending-power order
/// (matching `jax.numpy.polyfit`, using `faer` thin SVD for rank-deficient/underdetermined fits).
pub fn polyfit(x: &[f64], y: &[f64], deg: usize) -> Result<Vec<f64>, CoreIrError> {
    if x.is_empty() {
        return Err(type_error("expected non-empty vector for x"));
    }
    if x.len() != y.len() {
        return Err(type_error("expected x and y to have same length"));
    }
    let n = x.len();
    let m = deg + 1;
    let v = faer::Mat::<f64>::from_fn(n, m, |r, c| x[r].powi((m - 1 - c) as i32));
    let svd = v
        .thin_svd()
        .map_err(|e| value_error(format!("SVD failed in polyfit: {e:?}")))?;
    let u = svd.U();
    let s = svd.S().column_vector();
    let vt = svd.V();
    let k = s.nrows();
    let max_s = (0..k).map(|i| s[i]).fold(0.0_f64, f64::max);
    let rcond = (n.max(m) as f64) * f64::EPSILON * max_s;
    let mut c = vec![0.0_f64; m];
    for i in 0..k {
        if s[i] > rcond {
            let ut_y: f64 = (0..n).map(|r| u[(r, i)] * y[r]).sum();
            let scale = ut_y / s[i];
            for j in 0..m {
                c[j] += vt[(j, i)] * scale;
            }
        }
    }
    Ok(c)
}

/// Evaluates a Chebyshev series `sum_k c[k] * T_k(x)` using Clenshaw's recurrence.
pub fn chebval(x: f64, c: &[f64]) -> f64 {
    if c.is_empty() {
        return 0.0;
    }
    if c.len() == 1 {
        return c[0];
    }
    let x2 = 2.0 * x;
    let mut c0 = c[c.len() - 2];
    let mut c1 = c[c.len() - 1];
    for &coef in c[..c.len() - 2].iter().rev() {
        let tmp = c0;
        c0 = coef - c1;
        c1 = tmp + c1 * x2;
    }
    c0 + c1 * x
}

/// Evaluates a Legendre series `sum_k c[k] * P_k(x)` using the three-term recurrence.
pub fn legval(x: f64, c: &[f64]) -> f64 {
    if c.is_empty() {
        return 0.0;
    }
    let mut p0 = 1.0;
    let mut sum = c[0] * p0;
    if c.len() == 1 {
        return sum;
    }
    let mut p1 = x;
    sum += c[1] * p1;
    for (k, &coef) in c.iter().enumerate().skip(2) {
        let kf = k as f64;
        let p2 = ((2.0 * kf - 1.0) * x * p1 - (kf - 1.0) * p0) / kf;
        sum += coef * p2;
        p0 = p1;
        p1 = p2;
    }
    sum
}

/// Evaluates a physicists' Hermite series `sum_k c[k] * H_k(x)`.
pub fn hermval(x: f64, c: &[f64]) -> f64 {
    if c.is_empty() {
        return 0.0;
    }
    let mut h0 = 1.0;
    let mut sum = c[0] * h0;
    if c.len() == 1 {
        return sum;
    }
    let mut h1 = 2.0 * x;
    sum += c[1] * h1;
    for (k, &coef) in c.iter().enumerate().skip(2) {
        let h2 = 2.0 * x * h1 - 2.0 * (k - 1) as f64 * h0;
        sum += coef * h2;
        h0 = h1;
        h1 = h2;
    }
    sum
}

/// Evaluates a Laguerre series `sum_k c[k] * L_k(x)` using the three-term recurrence.
pub fn lagval(x: f64, c: &[f64]) -> f64 {
    if c.is_empty() {
        return 0.0;
    }
    let mut l0 = 1.0;
    let mut sum = c[0] * l0;
    if c.len() == 1 {
        return sum;
    }
    let mut l1 = 1.0 - x;
    sum += c[1] * l1;
    for (k, &coef) in c.iter().enumerate().skip(2) {
        let kf = k as f64;
        let l2 = ((2.0 * kf - 1.0 - x) * l1 - (kf - 1.0) * l0) / kf;
        sum += coef * l2;
        l0 = l1;
        l1 = l2;
    }
    sum
}

/// Finds the real/complex roots of polynomial `p` (highest degree first) via Durand-Kerner iteration.
/// Returns `(re, im)` pairs sorted by real part.
pub fn roots(p: &[f64], strip_zeros: bool) -> Vec<(f64, f64)> {
    if p.len() <= 1 {
        return Vec::new();
    }
    let total_deg = p.len() - 1;
    let start = p.iter().position(|&c| c != 0.0).unwrap_or(p.len());
    let coeffs = &p[start..];
    let mut result = if coeffs.len() <= 1 {
        Vec::new()
    } else {
        let lead = coeffs[0];
        let deg = coeffs.len() - 1;
        let monic: Vec<f64> = coeffs.iter().map(|&c| c / lead).collect();
        if deg == 1 {
            vec![(-monic[1], 0.0)]
        } else if deg == 2 {
            let b = monic[1];
            let c = monic[2];
            let disc = b * b - 4.0 * c;
            let mut out = if disc >= 0.0 {
                let s = disc.sqrt();
                vec![((-b - s) * 0.5, 0.0), ((-b + s) * 0.5, 0.0)]
            } else {
                let s = (-disc).sqrt();
                vec![(-b * 0.5, -s * 0.5), (-b * 0.5, s * 0.5)]
            };
            out.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
            out
        } else {
            let cmul = |a: (f64, f64), b: (f64, f64)| (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0);
            let cdiv = |a: (f64, f64), b: (f64, f64)| {
                let denom = b.0 * b.0 + b.1 * b.1;
                ((a.0 * b.0 + a.1 * b.1) / denom, (a.1 * b.0 - a.0 * b.1) / denom)
            };
            let eval_poly = |z: (f64, f64)| {
                let mut acc = (monic[0], 0.0);
                for &c in &monic[1..] {
                    let p = cmul(acc, z);
                    acc = (p.0 + c, p.1);
                }
                acc
            };
            let radius = 1.0 + monic[1..].iter().map(|c| c.abs()).fold(0.0_f64, f64::max);
            let mut z: Vec<(f64, f64)> = (0..deg)
                .map(|k| {
                    let angle = 2.0 * std::f64::consts::PI * (k as f64) / (deg as f64) + 0.37;
                    (radius * angle.cos(), radius * angle.sin())
                })
                .collect();
            for _ in 0..500 {
                let mut max_step = 0.0_f64;
                for i in 0..deg {
                    let mut denom = (1.0, 0.0);
                    for j in 0..deg {
                        if i != j {
                            denom = cmul(denom, (z[i].0 - z[j].0, z[i].1 - z[j].1));
                        }
                    }
                    let delta = cdiv(eval_poly(z[i]), denom);
                    z[i] = (z[i].0 - delta.0, z[i].1 - delta.1);
                    max_step = max_step.max((delta.0 * delta.0 + delta.1 * delta.1).sqrt());
                }
                if max_step < 1e-12 {
                    break;
                }
            }
            for root in &mut z {
                if root.1.abs() < 1e-10 {
                    root.1 = 0.0;
                }
            }
            z.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
            z
        }
    };
    if !strip_zeros {
        result.resize(total_deg, (f64::NAN, f64::NAN));
    }
    result
}
