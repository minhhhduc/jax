use jax::example_libraries::optimizers::{clip_grads, l2_norm, AdagradState, MomentumState};
use jax::example_libraries::stax::{avg_pool_1d, layer_norm, max_pool_1d};

#[test]
fn optimizers_and_stax_extensions_work() {
    assert!((l2_norm(&[3.0, 4.0]) - 5.0).abs() < 1e-12);
    let clipped = clip_grads(&[3.0, 4.0], 2.5);
    assert!((l2_norm(&clipped) - 2.5).abs() < 1e-12);
    assert_eq!(clip_grads(&[1.0, 0.0], 5.0), vec![1.0, 0.0]);

    let mut mom = MomentumState::init(vec![1.0, 2.0]);
    mom.update(&[2.0, 4.0], 0.5, 0.9);
    assert!(mom.params[0] < 1.0);

    let mut ada = AdagradState::init(vec![1.0]);
    ada.update(&[2.0], 0.1, 1e-8);
    assert!(ada.params[0] < 1.0);

    let ln = layer_norm(&[1.0, 2.0, 3.0], 1e-5);
    assert!(ln.iter().sum::<f64>().abs() < 1e-12);

    assert_eq!(max_pool_1d(&[1.0, 5.0, 2.0, 4.0], 2, 2), vec![5.0, 4.0]);
    assert_eq!(avg_pool_1d(&[1.0, 5.0, 2.0, 4.0], 2, 2), vec![3.0, 3.0]);
}
