use jax::example_libraries::stax::{DenseParams, dense_apply, log_softmax, relu, sigmoid, softmax, tanh};

#[test]
fn stax_dense_and_activations_work() {
    let params = DenseParams::new(vec![1.0, 2.0, 3.0, 4.0], vec![0.5, -0.5], 2, 2).unwrap();
    let out = dense_apply(&params, &[1.0, 1.0], 1).unwrap();
    assert_eq!(out, vec![4.5, 5.5]);
    assert_eq!(relu(&[-1.0, 0.0, 2.0]), vec![0.0, 0.0, 2.0]);
    assert!((sigmoid(&[0.0])[0] - 0.5).abs() < 1e-12);
    assert_eq!(tanh(&[0.0]), vec![0.0]);

    let probs = softmax(&[1.0, 2.0, 3.0]);
    assert!((probs.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    let lprobs = log_softmax(&[1.0, 2.0, 3.0]);
    for (p, lp) in probs.iter().zip(lprobs.iter()) {
        assert!((lp.exp() - p).abs() < 1e-12);
    }

    assert!(DenseParams::new(vec![1.0], vec![0.0], 2, 2).is_err());
    assert!(dense_apply(&params, &[1.0], 1).is_err());
}
