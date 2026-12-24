#[path = "../examples/differentially_private_sgd.rs"]
#[allow(dead_code)]
mod differentially_private_sgd;
#[path = "../examples/onnx2xla.rs"]
#[allow(dead_code)]
mod onnx2xla;
#[path = "../examples/spmd_mnist_classifier_fromscratch.rs"]
#[allow(dead_code, unused_imports)]
mod spmd_mnist_classifier_fromscratch;

use jax::_src::random::prng::PrngKey;

#[test]
fn dpsgd_contracts_preserve_defaults_clipping_and_shapes() {
    let config = differentially_private_sgd::DpSgdConfig::default();
    config.validate().unwrap();
    assert_eq!(config.batch_size, 256);
    assert_eq!(differentially_private_sgd::clipped_grad(&[3.0, 4.0], 1.0).unwrap().len(), 2);
    let gradients = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
    assert_eq!(differentially_private_sgd::private_grad(
        &gradients,
        PrngKey::from_seed(1),
        1.0,
        0.0,
        2,
    ).unwrap().len(), 2);
    let (images, labels, shape) = differentially_private_sgd::shape_as_image(&vec![0.0; 784], &[1.0], true).unwrap();
    assert_eq!((images.len(), labels.len(), shape), (784, 1, vec![1, 1, 28, 28, 1]));
    assert!(differentially_private_sgd::compute_epsilon(10, 60_000, 1e-5, 256, 1.1).unwrap().is_finite());
}

#[test]
fn onnx_contracts_preserve_tensor_ops_and_graph_dispatch() {
    let a = onnx2xla::OnnxTensor::new(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]).unwrap();
    let b = onnx2xla::OnnxTensor::new(vec![10.0, 20.0], vec![2]).unwrap();
    assert_eq!(onnx2xla::onnx_add(&a, &b, None, true).unwrap().data, vec![11.0, 22.0, 13.0, 24.0]);
    let pooled = onnx2xla::onnx_maxpool(&a, &[2, 1], None, None).unwrap();
    assert_eq!((pooled.shape, pooled.data), (vec![1, 2], vec![3.0, 4.0]));

    let graph = onnx2xla::OnnxGraph {
        inputs: vec!["x".into(), "y".into()],
        nodes: vec![onnx2xla::OnnxNode {
            op: onnx2xla::OnnxOp::Add { axis: None, broadcast: false },
            inputs: vec!["x".into(), "y".into()],
            outputs: vec!["z".into()],
        }],
        outputs: vec!["z".into()],
        ..Default::default()
    };
    assert_eq!(onnx2xla::interpret_onnx(&graph, &[a.clone(), a]).unwrap()[0].data, vec![2.0, 4.0, 6.0, 8.0]);
    assert_eq!(onnx2xla::onnx_conv_descriptor(4, &[4, 4, 3, 3], 1, Some(&[3, 3]), None, None).unwrap(), 2);
}

#[test]
fn spmd_contracts_preserve_batch_mesh_and_parameter_update() {
    let contract = spmd_mnist_classifier_fromscratch::configure_spmd("cpu", 4, 130).unwrap();
    assert_eq!(contract.batch_size, 128);
    assert_eq!(spmd_mnist_classifier_fromscratch::batch_ranges(5, 2).unwrap(), vec![(0, 2), (2, 4), (4, 5)]);
    let mut params = spmd_mnist_classifier_fromscratch::init_random_params(0.1, &[2, 2], PrngKey::from_seed(3)).unwrap();
    let grads = params.clone();
    let before = params[0].weights[0];
    spmd_mnist_classifier_fromscratch::train_step(&mut params, &grads, 0.1).unwrap();
    assert!(params[0].weights[0] != before);
}
