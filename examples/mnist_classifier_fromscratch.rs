//! Python-free Rust port of `examples/mnist_classifier_fromscratch.py`.

use jax::_src::nn::initializers::normal;
use jax::_src::random::prng::PrngKey;
use jax::example_libraries::optimizers::{sgd_update, SgdState};
use jax::example_libraries::stax::{dense_apply, relu, DenseParams};

fn main() {
    let key = PrngKey::from_seed(1);
    let w = normal(key, 8, 0.1);
    let p = DenseParams::new(w.clone(), vec![0.0; 2], 4, 2).expect("valid params");
    let h = relu(&dense_apply(&p, &[1.0, -1.0, 0.5, 0.2], 1).expect("forward"));
    let mut opt = SgdState { params: w };
    sgd_update(&mut opt, &vec![0.01; 8], 0.1);
    println!("mnist_fromscratch: hidden={h:?}");
}
