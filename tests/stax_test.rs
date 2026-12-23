use jax::example_libraries::stax::{
    BatchNorm, Conv, Dense, DenseParams, Dropout, FanInSum, Flatten, Identity, MaxPool, Relu,
    dense_apply, log_softmax, relu, sigmoid, softmax, tanh,
};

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

    assert_eq!(Dense(2).unwrap().name, "Dense");
    assert_eq!(
        Conv(2, &[3, 3], Some(&[1, 1]), "VALID").unwrap().name,
        "GeneralConv"
    );
    assert_eq!(MaxPool(&[2, 2], None, "SAME").unwrap().name, "MaxPool");
    assert_eq!(
        BatchNorm(&[0, 1], 1e-5, true, true).unwrap().name,
        "BatchNorm"
    );
    assert_eq!(Dropout(0.5, "train").unwrap().name, "Dropout");
    assert_eq!(Flatten.name, "Flatten");
    assert_eq!(Identity.name, "Identity");
    assert_eq!(FanInSum.name, "FanInSum");
    assert_eq!(Relu.name, "Relu");
}
