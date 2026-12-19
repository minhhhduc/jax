//! Python-free Rust port of `examples/differentially_private_sgd.py`.

use jax::_src::nn::initializers::normal;
use jax::_src::random::prng::PrngKey;
use jax::example_libraries::optimizers::{clip_grads, sgd_update, SgdState};

fn main() {
    let key = PrngKey::from_seed(42);
    let max_norm = 1.0;
    let noise_multiplier = 0.5;
    let raw_grad = vec![3.0, 4.0, 0.0, -2.0];
    let mut clipped = clip_grads(&raw_grad, max_norm);
    let noise = normal(key, clipped.len(), max_norm * noise_multiplier);
    for (g, n) in clipped.iter_mut().zip(noise.iter()) {
        *g += n;
    }

    let mut state = SgdState {
        params: vec![0.0; raw_grad.len()],
    };
    sgd_update(&mut state, &clipped, 0.1);
    println!("dp_sgd: updated_params={:?}", state.params);
}
