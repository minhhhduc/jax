//! Port of `jax/_src/scipy/optimize/line_search.py` (Wolfe/Armijo line search).

/// Result returned by [`line_search_armijo`] (mirrors `_LineSearchResults`).
#[derive(Clone, Debug)]
pub struct LineSearchResults {
    pub failed: bool,
    pub nit: usize,
    pub nfev: usize,
    pub a_k: f64,
    pub f_k: f64,
    pub g_k: Vec<f64>,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// Perform a backtracking Armijo line search along descent direction `pk`.
pub fn line_search_armijo(
    f: impl Fn(&[f64]) -> f64,
    grad: impl Fn(&[f64]) -> Vec<f64>,
    xk: &[f64],
    pk: &[f64],
    f_0: f64,
    g_0: &[f64],
    c1: f64,
    maxiter: usize,
) -> LineSearchResults {
    let slope = dot(g_0, pk);
    if slope >= 0.0 {
        return LineSearchResults {
            failed: true,
            nit: 0,
            nfev: 0,
            a_k: 0.0,
            f_k: f_0,
            g_k: g_0.to_vec(),
        };
    }
    let mut alpha = 1.0;
    let mut x_trial = vec![0.0; xk.len()];
    for nit in 1..=maxiter {
        for i in 0..xk.len() {
            x_trial[i] = xk[i] + alpha * pk[i];
        }
        let f_trial = f(&x_trial);
        if f_trial <= f_0 + c1 * alpha * slope {
            let g_trial = grad(&x_trial);
            return LineSearchResults {
                failed: false,
                nit,
                nfev: nit,
                a_k: alpha,
                f_k: f_trial,
                g_k: g_trial,
            };
        }
        alpha *= 0.5;
    }
    LineSearchResults {
        failed: true,
        nit: maxiter,
        nfev: maxiter,
        a_k: alpha,
        f_k: f_0,
        g_k: g_0.to_vec(),
    }
}
