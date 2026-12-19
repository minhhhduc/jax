//! Port of `jax/_src/lax/exp_log.py` (exponential and logarithmic helpers).

pub fn exp(x: f64) -> f64 {
    x.exp()
}

pub fn expm1(x: f64) -> f64 {
    x.exp_m1()
}

pub fn exp2(x: f64) -> f64 {
    x.exp2()
}

pub fn log(x: f64) -> f64 {
    x.ln()
}

pub fn log1p(x: f64) -> f64 {
    x.ln_1p()
}

pub fn log2(x: f64) -> f64 {
    x.log2()
}

pub fn log10(x: f64) -> f64 {
    x.log10()
}

pub fn logistic(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}
