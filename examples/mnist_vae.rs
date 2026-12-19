//! Python-free Rust port of `examples/mnist_vae.py` (reparameterization + KL).

use jax::_src::nn::initializers::normal;
use jax::_src::random::prng::PrngKey;

fn gaussian_kl(mu: &[f64], logvar: &[f64]) -> f64 {
    -0.5 * mu
        .iter()
        .zip(logvar.iter())
        .map(|(&m, &lv)| 1.0 + lv - m * m - lv.exp())
        .sum::<f64>()
}

fn main() {
    let key = PrngKey::from_seed(3);
    let mu = vec![0.1_f64, -0.2, 0.0];
    let logvar = vec![0.0_f64, -0.1, 0.2];
    let eps = normal(key, mu.len(), 1.0);
    let z: Vec<f64> = (0..mu.len())
        .map(|i| mu[i] + (0.5 * logvar[i]).exp() * eps[i])
        .collect();
    println!("mnist_vae: kl={:.6}, z={z:?}", gaussian_kl(&mu, &logvar));
}
