use jax::example_libraries::optimizers::{
    AdagradState, MomentumState, adamax, clip_grads, inverse_time_decay, l2_norm, polynomial_decay,
};
use jax::example_libraries::stax::{
    LayerContract, avg_pool_1d, fan_in_concat, layer_norm, max_pool_1d, parallel, serial,
    shape_dependent,
};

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

    assert!((inverse_time_decay(1.0, 10.0, 1.0, false).at(10) - 0.5).abs() < 1e-12);
    assert!((polynomial_decay(1.0, 10.0, 0.0, 1.0).at(5) - 0.5).abs() < 1e-12);
    assert!(adamax(0.1, 0.9, 0.999, 1e-8).is_ok());
}

#[test]
fn stax_2d_and_losses_work() {
    use jax::example_libraries::stax::{
        avg_pool_2d, binary_cross_entropy_with_logits, conv2d_valid, max_pool_2d,
        softmax_cross_entropy,
    };
    let img = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
    let k = vec![1.0, 0.0, 0.0, 1.0];
    assert_eq!(
        conv2d_valid(&img, (3, 3), &k, (2, 2)).unwrap(),
        vec![6.0, 8.0, 12.0, 14.0]
    );

    let m = vec![1.0, 3.0, 2.0, 4.0];
    assert_eq!(max_pool_2d(&m, (2, 2), (2, 2), (2, 2)), vec![4.0]);
    assert_eq!(avg_pool_2d(&m, (2, 2), (2, 2), (2, 2)), vec![2.5]);

    let ce = softmax_cross_entropy(&[0.0, 0.0], &[1.0, 0.0]).unwrap();
    assert!((ce - 2.0_f64.ln()).abs() < 1e-12);
    let bce = binary_cross_entropy_with_logits(&[0.0], &[1.0]).unwrap();
    assert!((bce - 2.0_f64.ln()).abs() < 1e-12);

    let layer = LayerContract {
        name: "test",
        init_requires_rng: true,
        apply_accepts_rng: true,
        shape_dependent: false,
        input_arity: Some(1),
    };
    assert_eq!(serial(&[layer]).unwrap().name, "serial");
    assert_eq!(parallel(&[layer, layer]).unwrap().input_arity, Some(2));
    assert_eq!(fan_in_concat(-1).name, "FanInConcat");
    assert!(shape_dependent().shape_dependent);
}
