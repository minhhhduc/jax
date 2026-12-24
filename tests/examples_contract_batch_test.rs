#[path = "../examples/advi.rs"]
#[allow(dead_code)]
mod advi;
#[path = "../examples/datasets.rs"]
#[allow(dead_code)]
mod datasets;
#[path = "../examples/mnist_classifier.rs"]
#[allow(dead_code)]
mod mnist_classifier;
#[path = "../examples/mnist_classifier_fromscratch.rs"]
#[allow(dead_code)]
mod mnist_classifier_fromscratch;
#[path = "../examples/mnist_vae.rs"]
#[allow(dead_code)]
mod mnist_vae;

use jax::_src::random::prng::PrngKey;

#[test]
fn advi_contracts_preserve_sampling_density_and_batching() {
    let mean = [0.0, 1.0];
    let log_std = [0.0, -0.25];
    let sample = advi::diag_gaussian_sample(PrngKey::from_seed(1), &mean, &log_std).unwrap();
    assert_eq!(sample.len(), 2);
    assert!((advi::diag_gaussian_logpdf(&[0.0], &[0.0], &[0.0]).unwrap()
        + 0.5 * std::f64::consts::TAU.ln())
        .abs()
        < 1e-12);
    assert!(advi::batch_elbo(
        |value| -value.iter().map(|v| v * v).sum::<f64>(),
        PrngKey::from_seed(2),
        &mean,
        &log_std,
        3
    )
    .is_ok());
    assert!(advi::funnel_log_density(&[0.0, 0.0]).is_ok());
}

#[test]
fn dataset_contracts_preserve_flatten_one_hot_and_headers() {
    let (flat, shape) = datasets::partial_flatten(&[1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
    assert_eq!((flat, shape), (vec![1.0, 2.0, 3.0, 4.0], (2, 2)));
    assert_eq!(datasets::one_hot(&[0, 2], 3), vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0]);

    let mut labels = vec![0, 0, 8, 1, 0, 0, 0, 4];
    labels.extend_from_slice(&[0, 1, 2, 3]);
    assert_eq!(datasets::parse_labels(&labels).unwrap(), vec![0, 1, 2, 3]);

    let mut images = vec![0, 0, 8, 3, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 2];
    images.extend_from_slice(&[5, 6]);
    assert_eq!(datasets::parse_images(&images).unwrap(), (vec![5, 6], [1, 1, 2]));
}

#[test]
fn classifier_contracts_preserve_layer_shapes_loss_and_accuracy() {
    let params = mnist_classifier::init_random_params(PrngKey::from_seed(3), &[2, 3, 2]).unwrap();
    let inputs = [1.0, 0.5, -0.25, 0.75];
    let targets = [1.0, 0.0, 0.0, 1.0];
    assert_eq!(mnist_classifier::predict(&params, &inputs, 2).unwrap().len(), 4);
    assert!(mnist_classifier::loss(&params, &inputs, &targets, 2).unwrap().is_finite());
    assert!((0.0..=1.0).contains(&mnist_classifier::accuracy(&params, &inputs, &targets, 2).unwrap()));
}

#[test]
fn fromscratch_classifier_contracts_preserve_tanh_network() {
    let params = mnist_classifier_fromscratch::init_random_params(
        0.1,
        &[2, 3, 2],
        PrngKey::from_seed(4),
    )
    .unwrap();
    let outputs = mnist_classifier_fromscratch::predict(&params, &[1.0, -1.0], 1).unwrap();
    assert_eq!(outputs.len(), 2);
    assert!(mnist_classifier_fromscratch::loss(&params, &[1.0, -1.0], &[1.0, 0.0], 1)
        .unwrap()
        .is_finite());
}

#[test]
fn vae_contracts_preserve_gaussian_bernoulli_and_grid_helpers() {
    assert_eq!(mnist_vae::gaussian_kl(&[0.0], &[1.0]).unwrap(), 0.0);
    assert_eq!(mnist_vae::gaussian_sample(PrngKey::from_seed(5), &[0.0], &[0.0]).unwrap(), vec![0.0]);
    assert!(mnist_vae::bernoulli_logpdf(&[0.0, 1.0], &[true, false]).unwrap().is_finite());
    assert_eq!(mnist_vae::image_grid(1, 1, &[1.0, 2.0, 3.0, 4.0], (2, 2)).unwrap().len(), 4);
}
