use jax::_src::hypothesis_test_util::{HypothesisProfile, HypothesisShard};
use jax::_src::public_test_util::{check_close, inner_prod, numerical_jvp, safe_subtract, EPS};
use jax::_src::test_multiprocess::MultiprocessTestConfig;

#[test]
fn test_helper_contracts_validate_and_delegate_numeric_work() {
    assert_eq!(EPS, 1e-4);
    assert_eq!(HypothesisProfile::parse("deterministic").unwrap(), HypothesisProfile::Deterministic);
    assert!(HypothesisProfile::parse("unknown").is_err());

    let shard = HypothesisShard {
        process_index: 1,
        process_shards: 2,
        thread_index: 0,
        thread_shards: 3,
    };
    assert_eq!(shard.global_index().unwrap(), (3, 6));

    assert_eq!(safe_subtract(&[1.0, 2.0], &[1.0, 1.5]).unwrap(), vec![0.0, 0.5]);
    assert_eq!(inner_prod(&[1.0, 2.0], &[3.0, 4.0]).unwrap(), 11.0);
    let jvp = numerical_jvp(|x| vec![x[0] * x[0]], &[2.0], &[1.0], 1e-4).unwrap();
    assert!((jvp[0] - 4.0).abs() < 1e-6);
    check_close(&[1.0, 2.0], &[1.0 + 1e-6, 2.0], None, None).unwrap();
}

#[test]
fn multiprocess_config_rejects_invalid_worker_ids() {
    assert_eq!(MultiprocessTestConfig::single_process().process_id, 0);
    assert!(MultiprocessTestConfig::new(0, 0).is_err());
    assert!(MultiprocessTestConfig::new(2, 2).is_err());
    assert_eq!(MultiprocessTestConfig::new(2, 1).unwrap().num_processes, 2);
}
