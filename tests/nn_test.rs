//! Port of core cases from `jax/tests/nn_test.py`.
use jax::_src::random::prng::PrngKey;
use jax::nn::initializers::{glorot_uniform, normal, ones, zeros};
use jax::nn::{
    NN_PUBLIC_SIGNATURES, get_scaled_dot_general_config, has_initializer_export, has_nn_export,
};

#[test]
fn nn_initializers_shapes_and_stats() {
    assert_eq!(zeros(4), vec![0.0; 4]);
    assert_eq!(ones(3), vec![1.0; 3]);
    let key = PrngKey::from_seed(11);
    assert_eq!(glorot_uniform(key, 4, 8).len(), 32);
    let n = normal(key, 256, 1.0);
    assert_eq!(n.len(), 256);
    assert!(n.iter().all(|v| v.is_finite()));
}

#[test]
fn extra_initializers_work() {
    use jax::_src::nn::initializers::{
        compute_fans, delta_orthogonal, orthogonal, truncated_normal,
    };
    let key = PrngKey::from_seed(42);
    assert_eq!(compute_fans(&[3, 3, 16, 32], -2, -1), (144, 288));
    let tn = truncated_normal(key, 64, 0.5, -2.0, 2.0);
    assert_eq!(tn.len(), 64);
    assert!(tn.iter().all(|&v| (-1.0..=1.0).contains(&v)));
    let o = orthogonal(key, 4, 4, 1.0);
    assert_eq!(o.len(), 16);
    assert!(o.iter().all(|v| v.is_finite()));
    let d = delta_orthogonal(key, 3, 2.0);
    assert_eq!(d.len(), 9);
}

#[test]
fn initializer_axis_and_variance_contracts_match_source() {
    use jax::_src::nn::initializers::{
        Distribution, FanMode, compute_fans_with_axes, variance_scaling_denominator,
        variance_scaling_variance,
    };

    assert_eq!(FanMode::parse("fan_geo_avg").unwrap(), FanMode::FanGeoAvg);
    assert_eq!(
        Distribution::parse("truncated_normal").unwrap(),
        Distribution::TruncatedNormal
    );
    assert!(FanMode::parse("bad").is_err());
    assert_eq!(
        compute_fans_with_axes(&[3, 3, 16, 32], &[-2], &[-1], &[]).unwrap(),
        (144.0, 288.0)
    );
    assert!(compute_fans_with_axes(&[3], &[-2], &[-1], &[]).is_err());
    assert_eq!(
        variance_scaling_denominator(4.0, 16.0, FanMode::FanGeoAvg),
        8.0
    );
    assert_eq!(
        variance_scaling_variance(2.0, 4.0, 8.0, FanMode::FanAvg),
        1.0 / 3.0
    );
}

#[test]
fn nn_public_facade_and_scaled_config_contracts() {
    assert!(has_nn_export("hard_swish"));
    assert!(has_nn_export("get_scaled_dot_general_config"));
    assert!(
        NN_PUBLIC_SIGNATURES
            .iter()
            .any(|signature| signature.starts_with("logsumexp"))
    );
    assert!(has_initializer_export("xavier_uniform"));

    let nvfp4 = get_scaled_dot_general_config("nvfp4", None).unwrap();
    assert_eq!(nvfp4.block_size, 16);
    assert_eq!(nvfp4.global_scale, Some(1.0));
    let mxfp4 = get_scaled_dot_general_config("mxfp4", None).unwrap();
    assert_eq!(mxfp4.block_size, 32);
    assert!(get_scaled_dot_general_config("mxfp4", Some(1.0)).is_err());
    assert!(get_scaled_dot_general_config("unsupported", None).is_err());
}
