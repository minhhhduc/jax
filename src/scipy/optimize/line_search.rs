//! Port of `jax/_src/scipy/optimize/line_search.py` (Wolfe/Armijo line search).

/// Result returned by [`line_search_armijo`] (mirrors `_LineSearchResults`).
#[derive(Clone, Debug)]
pub struct LineSearchResults {
    pub failed: bool,
    pub nit: usize,
    pub nfev: usize,
    pub ngev: usize,
    pub k: usize,
    pub a_k: f64,
    pub f_k: f64,
    pub g_k: Vec<f64>,
    pub status: i32,
}

/// Strong-Wolfe parameters accepted by the source line-search contract.
#[derive(Clone, Copy, Debug)]
pub struct LineSearchOptions {
    pub c1: f64,
    pub c2: f64,
    pub maxiter: usize,
}

impl Default for LineSearchOptions {
    fn default() -> Self {
        Self {
            c1: 1e-4,
            c2: 0.9,
            maxiter: 20,
        }
    }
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
            ngev: 0,
            k: 0,
            a_k: 0.0,
            f_k: f_0,
            g_k: g_0.to_vec(),
            status: 1,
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
                ngev: 1,
                k: nit,
                a_k: alpha,
                f_k: f_trial,
                g_k: g_trial,
                status: 0,
            };
        }
        alpha *= 0.5;
    }
    LineSearchResults {
        failed: true,
        nit: maxiter,
        nfev: maxiter,
        ngev: 0,
        k: maxiter,
        a_k: alpha,
        f_k: f_0,
        g_k: g_0.to_vec(),
        status: 3,
    }
}

/// Derivative-free golden-section search minimizing `f` on `[a, b]`.
pub fn golden_section_minimize<F>(f: F, mut a: f64, mut b: f64, tol: f64, max_iter: usize) -> f64
where
    F: Fn(f64) -> f64,
{
    let phi = 0.5 * (5.0_f64.sqrt() - 1.0);
    let mut c = b - phi * (b - a);
    let mut d = a + phi * (b - a);
    let mut fc = f(c);
    let mut fd = f(d);
    for _ in 0..max_iter {
        if (b - a).abs() <= tol {
            break;
        }
        if fc < fd {
            b = d;
            d = c;
            fd = fc;
            c = b - phi * (b - a);
            fc = f(c);
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + phi * (b - a);
            fd = f(d);
        }
    }
    0.5 * (a + b)
}
