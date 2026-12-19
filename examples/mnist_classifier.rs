//! Python-free Rust port of `examples/mnist_classifier.py` using `stax` and `optimizers`.

use jax::_src::nn::initializers::glorot_uniform;
use jax::_src::random::prng::PrngKey;
use jax::example_libraries::optimizers::AdamState;
use jax::example_libraries::stax::{dense_apply, softmax_cross_entropy, DenseParams};

fn main() {
    let key = PrngKey::from_seed(0);
    let in_dim = 4;
    let out_dim = 2;
    let w = glorot_uniform(key, in_dim, out_dim);
    let b = vec![0.0; out_dim];
    let params = DenseParams::new(w.clone(), b, in_dim, out_dim).expect("valid dense params");

    let x = vec![1.0, 0.5, -0.5, 0.2];
    let target = vec![1.0, 0.0];
    let logits = dense_apply(&params, &x, 1).expect("forward pass");
    let loss = softmax_cross_entropy(&logits, &target).expect("cross-entropy loss");

    let mut opt = AdamState::init(w);
    opt.update(&vec![0.01; in_dim * out_dim], 1e-2, 0.9, 0.999, 1e-8);
    println!("mnist_classifier: initial_loss={loss:.6}, step={}", opt.step);
}
