//! Port of `jax/scipy/spatial/distance.py` (core vector distance metrics).

/// Euclidean (L2) distance between equal-length vectors.
pub fn euclidean(u: &[f64], v: &[f64]) -> Result<f64, &'static str> {
    if u.len() != v.len() {
        return Err("vectors must have equal length");
    }
    Ok(u.iter()
        .zip(v.iter())
        .map(|(&a, &b)| (a - b) * (a - b))
        .sum::<f64>()
        .sqrt())
}

/// Manhattan (cityblock / L1) distance between equal-length vectors.
pub fn cityblock(u: &[f64], v: &[f64]) -> Result<f64, &'static str> {
    if u.len() != v.len() {
        return Err("vectors must have equal length");
    }
    Ok(u.iter().zip(v.iter()).map(|(&a, &b)| (a - b).abs()).sum())
}

/// Chebyshev (L-infinity) distance between equal-length vectors.
pub fn chebyshev(u: &[f64], v: &[f64]) -> Result<f64, &'static str> {
    if u.len() != v.len() {
        return Err("vectors must have equal length");
    }
    Ok(u.iter()
        .zip(v.iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f64, f64::max))
}

/// Cosine distance `1 - (u . v) / (||u|| ||v||)` between equal-length vectors.
pub fn cosine(u: &[f64], v: &[f64]) -> Result<f64, &'static str> {
    if u.len() != v.len() {
        return Err("vectors must have equal length");
    }
    let mut dot = 0.0;
    let mut nu = 0.0;
    let mut nv = 0.0;
    for (&a, &b) in u.iter().zip(v.iter()) {
        dot += a * b;
        nu += a * a;
        nv += b * b;
    }
    let denom = (nu * nv).sqrt();
    if denom == 0.0 {
        return Err("zero-norm vector in cosine distance");
    }
    Ok(1.0 - dot / denom)
}

/// Pairwise Euclidean distance matrix `[m, n]` between row-major `xa` (`[m, d]`) and `xb` (`[n, d]`),
/// parallelized across rows with `rayon`.
pub fn cdist_euclidean(
    xa: &[f64],
    m: usize,
    xb: &[f64],
    n: usize,
    d: usize,
) -> Result<Vec<f64>, &'static str> {
    use rayon::prelude::*;

    if xa.len() != m * d || xb.len() != n * d {
        return Err("cdist buffer length does not match shape");
    }
    let rows: Result<Vec<Vec<f64>>, &'static str> = (0..m)
        .into_par_iter()
        .map(|i| {
            let a = &xa[i * d..(i + 1) * d];
            let mut row = Vec::with_capacity(n);
            for j in 0..n {
                row.push(euclidean(a, &xb[j * d..(j + 1) * d])?);
            }
            Ok(row)
        })
        .collect();
    Ok(rows?.into_iter().flatten().collect())
}

/// Squared Euclidean distance between equal-length vectors.
pub fn sqeuclidean(u: &[f64], v: &[f64]) -> Result<f64, &'static str> {
    if u.len() != v.len() {
        return Err("vectors must have equal length");
    }
    Ok(u.iter().zip(v.iter()).map(|(&a, &b)| (a - b) * (a - b)).sum())
}

/// Canberra distance `sum(|u_i - v_i| / (|u_i| + |v_i|))` (skipping zero denominators).
pub fn canberra(u: &[f64], v: &[f64]) -> Result<f64, &'static str> {
    if u.len() != v.len() {
        return Err("vectors must have equal length");
    }
    Ok(u.iter()
        .zip(v.iter())
        .map(|(&a, &b)| {
            let denom = a.abs() + b.abs();
            if denom == 0.0 {
                0.0
            } else {
                (a - b).abs() / denom
            }
        })
        .sum())
}

/// Bray-Curtis dissimilarity `sum(|u_i - v_i|) / sum(|u_i + v_i|)`.
pub fn braycurtis(u: &[f64], v: &[f64]) -> Result<f64, &'static str> {
    if u.len() != v.len() {
        return Err("vectors must have equal length");
    }
    let num: f64 = u.iter().zip(v.iter()).map(|(&a, &b)| (a - b).abs()).sum();
    let den: f64 = u.iter().zip(v.iter()).map(|(&a, &b)| (a + b).abs()).sum();
    if den == 0.0 {
        Ok(0.0)
    } else {
        Ok(num / den)
    }
}

/// Hamming distance (fraction of disagreeing positions).
pub fn hamming(u: &[f64], v: &[f64]) -> Result<f64, &'static str> {
    if u.is_empty() || u.len() != v.len() {
        return Err("vectors must be non-empty and equal length");
    }
    let diff = u.iter().zip(v.iter()).filter(|(a, b)| a != b).count();
    Ok(diff as f64 / u.len() as f64)
}
