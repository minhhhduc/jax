//! Python-free Rust port of `examples/advi.py` (1-D Gaussian ELBO step).

use jax::_src::nn::initializers::normal;
use jax::_src::random::prng::PrngKey;
use jax::example_libraries::optimizers::AdamState;

fn main() {
    let key = PrngKey::from_seed(7);
    let eps = normal(key, 64, 1.0);
    let mu = 0.0_f64;
    let log_sigma = 0.0_f64;
    let sigma = log_sigma.exp();
    // Standard normal target log p(z) = -0.5 z^2
    let grad_mu: f64 = eps.iter().map(|&e| mu + sigma * e).sum::<f64>() / eps.len() as f64;
    let mut opt = AdamState::init(vec![mu, log_sigma]);
    opt.update(&[grad_mu, 0.0], 0.05, 0.9, 0.999, 1e-8);
    println!("advi: params={:?}", opt.params);
}
