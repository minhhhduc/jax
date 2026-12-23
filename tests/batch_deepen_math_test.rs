use jax::_src::cudnn::fusion::FusionOptions;
use jax::_src::cudnn::scaled_matmul_stablehlo::ScaledMatmulConfig;
use jax::_src::numpy::polynomial::{polydiv, roots_quadratic};
use jax::_src::pallas::pallas_call::PallasCallOptions;
use jax::_src::pallas::triton::TritonCompilerParams;
use jax::experimental::topologies::TopologyDescription;
use jax::experimental::transfer::{TransferDirection, TransferRequest};
use jax::scipy::signal::{blackman_window, hamming_window, hann_window};

#[test]
fn deepened_math_batch_works() {
    assert!(TopologyDescription::new("tpu", 8).supports_sharding(4));
    assert!(!TopologyDescription::new("tpu", 8).supports_sharding(3));

    assert!(TransferRequest::new(TransferDirection::DeviceToDevice, 64, 0, 1).is_ok());
    assert!(TransferRequest::new(TransferDirection::DeviceToDevice, 64, 0, 0).is_err());

    assert_eq!(
        PallasCallOptions::default()
            .with_grid(vec![2, 3, 4])
            .total_programs()
            .unwrap(),
        24
    );
    assert!(TritonCompilerParams::new(4, 2).validate().is_ok());
    assert!(TritonCompilerParams::new(3, 2).validate().is_err());
    assert!(FusionOptions::new(true).allow_reorder);
    assert_eq!(ScaledMatmulConfig::with_dtype("f8").preferred_element_type.as_deref(), Some("f8"));

    assert_eq!(roots_quadratic(1.0, -5.0, 6.0), vec![2.0, 3.0]);
    let (q, r) = polydiv(&[1.0, -3.0, 2.0], &[1.0, -1.0]).unwrap();
    assert_eq!(q, vec![1.0, -2.0]);
    assert_eq!(r, vec![0.0]);
    assert!(polydiv(&[1.0], &[0.0]).is_err());

    let h = hann_window(5);
    assert_eq!(h.len(), 5);
    assert!((h[0]).abs() < 1e-12);
    assert!((h[2] - 1.0).abs() < 1e-12);
    assert!((hamming_window(5)[0] - 0.08).abs() < 1e-12);
    assert!((blackman_window(5)[2] - 1.0).abs() < 1e-12);
}
