use jax::_src::debugger::cli_debugger::DEBUGGER_NAME as CLI_DBG;
use jax::_src::debugger::colab_debugger::DEBUGGER_NAME as COLAB_DBG;
use jax::_src::debugger::colab_lib::is_colab_available;
use jax::_src::debugger::web_debugger::DEBUGGER_NAME as WEB_DBG;
use jax::_src::nn::initializers::{
    constant, glorot_normal, glorot_uniform, he_normal, he_uniform, lecun_normal, lecun_uniform,
    normal, ones, uniform, zeros,
};
use jax::_src::random::prng::PrngKey;
use jax::nn::initializers::{kaiming_normal, kaiming_uniform, xavier_normal, xavier_uniform};

#[test]
fn nn_initializers_and_debugger_backends_work() {
    assert_eq!(zeros(3), vec![0.0, 0.0, 0.0]);
    assert_eq!(ones(2), vec![1.0, 1.0]);
    assert_eq!(constant(3.5, 2), vec![3.5, 3.5]);

    let key = PrngKey::from_seed(99);
    assert_eq!(uniform(key, 10, 2.0).len(), 10);
    let n = normal(key, 1000, 0.5);
    assert_eq!(n.len(), 1000);
    let mean = n.iter().sum::<f64>() / n.len() as f64;
    assert!(mean.abs() < 0.1);

    assert_eq!(glorot_uniform(key, 4, 8).len(), 32);
    assert_eq!(glorot_normal(key, 4, 8).len(), 32);
    assert_eq!(he_uniform(key, 4, 8).len(), 32);
    assert_eq!(he_normal(key, 4, 8).len(), 32);
    assert_eq!(lecun_uniform(key, 4, 8).len(), 32);
    assert_eq!(lecun_normal(key, 4, 8).len(), 32);
    assert_eq!(kaiming_uniform(key, 4, 8).len(), 32);
    assert_eq!(kaiming_normal(key, 4, 8).len(), 32);
    assert_eq!(xavier_uniform(key, 4, 8).len(), 32);
    assert_eq!(xavier_normal(key, 4, 8).len(), 32);

    assert_eq!(CLI_DBG, "cli");
    assert_eq!(COLAB_DBG, "colab");
    assert_eq!(WEB_DBG, "web");
    assert!(!is_colab_available());
}
