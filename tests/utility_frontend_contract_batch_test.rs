use jax::_src::blocked_sampler::KeyGrid;
use jax::_src::hypothesis_test_util::{
    HypothesisProfile, PropertyTestConfig, hypothesis_inner_test_shard,
    hypothesis_is_thread_safe, setup_hypothesis,
};
use jax::_src::lazy_loader::LazyModuleSpec;
use jax::_src::pickle_util::has_pickle_provider;
use jax::_src::public_test_util::{check_jvp_scalar, default_gradient_tolerance};
use jax::_src::random::prng::PrngKey;

#[test]
fn utility_contracts_cover_sharding_profiles_and_lazy_exports() {
    let grid = KeyGrid {
        shape: vec![2, 3],
        keys: (0..6).map(|value| PrngKey([0, value])).collect(),
    };
    assert_eq!(grid.get(&[1, 0]), Some(PrngKey([0, 3])));
    assert_eq!(grid.get(&[1, 3]), None);

    assert_eq!(PropertyTestConfig::default().max_examples, 30);
    assert_eq!(setup_hypothesis("interactive", 30).unwrap().max_examples, 1);
    assert!(matches!(HypothesisProfile::parse("deterministic"), Ok(HypothesisProfile::Deterministic)));
    assert!(hypothesis_inner_test_shard("example", 4).unwrap() < 4);
    assert!(hypothesis_is_thread_safe("6.136.9"));
    assert!(!hypothesis_is_thread_safe("6.136.8"));

    let spec = LazyModuleSpec::attach("jax.experimental", ["sparse"]);
    assert_eq!(spec.getattr("sparse").unwrap(), "jax.experimental.sparse");
    assert!(spec.getattr("missing").unwrap_err().to_string().contains("no attribute"));
    assert_eq!(default_gradient_tolerance("float32").unwrap(), 2e-3);
    assert!(!has_pickle_provider());
}

#[test]
fn public_test_jvp_contract_uses_finite_difference_boundary() {
    let f = |x: &[f64]| vec![x[0] * x[0]];
    let jvp = |x: &[f64], tangent: &[f64]| (f(x), vec![2.0 * x[0] * tangent[0]]);
    check_jvp_scalar(f, jvp, &[2.0], &[1.0], Some(1e-5), Some(1e-5), 1e-4).unwrap();
}
