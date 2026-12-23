use jax::_src::lax::digamma::digamma;
use jax::_src::lax::lgamma::lgamma;
use jax::_src::pallas::primitives::{load_p, program_id_p};
use jax::_src::random::threefry4x32::threefry_4x32;
use jax::_src::test_loader::filter_tests;
use jax::experimental::colocated_python::ColocatedSpec;
use jax::experimental::fused::FusedOptions;
use jax::experimental::jax2tf::ConvertOptions;
use jax::experimental::mosaic::MosaicConfig;
use jax::experimental::overlap::{is_overlap_enabled, with_overlap};
use jax::experimental::scheduling_groups::{current_scheduling_group, enter_scheduling_group};
use jax::experimental::thunky::Thunk;

#[test]
fn deepened_runtime_batch_works() {
    // lgamma(5) = ln(4!) = ln(24)
    assert!((lgamma(5.0) - 24.0_f64.ln()).abs() < 1e-10);
    // digamma(1) = -gamma (Euler-Mascheroni)
    assert!((digamma(1.0) + 0.577_215_664_901_532_9).abs() < 1e-9);
    assert!((digamma(2.0) - (1.0 - 0.577_215_664_901_532_9)).abs() < 1e-9);

    let a = threefry_4x32([1, 2, 3, 4], [0, 0, 0, 0]);
    let b = threefry_4x32([1, 2, 3, 4], [0, 0, 0, 1]);
    assert_ne!(a, b);
    assert_eq!(a, threefry_4x32([1, 2, 3, 4], [0, 0, 0, 0]));

    assert_eq!(program_id_p().name().unwrap(), "program_id");
    assert_eq!(load_p().name().unwrap(), "masked_load");

    assert!(FusedOptions::new(vec!["hbm".into()]).validate().is_ok());
    assert!(FusedOptions::new(vec!["".into()]).validate().is_err());

    {
        let _g = enter_scheduling_group("sg0");
        assert_eq!(current_scheduling_group().as_deref(), Some("sg0"));
    }
    assert!(current_scheduling_group().is_none());

    {
        let _o = with_overlap(true);
        assert!(is_overlap_enabled());
    }
    assert!(!is_overlap_enabled());

    assert!(ConvertOptions::default().with_native_serialization(true).with_enable_xla(true).enable_xla);
    assert_eq!(MosaicConfig::for_arch("sm_90").target_arch.as_deref(), Some("sm_90"));
    let mut th = Thunk::<u32>::empty();
    assert_eq!(*th.get_or_init(|| 42), 42);
    assert_eq!(*th.get_or_init(|| 99), 42);
    assert_eq!(ColocatedSpec::new("w", 2).num_devices, 2);
    assert_eq!(filter_tests(&["alpha_test", "beta_test"], Some("beta")), vec!["beta_test"]);
}
