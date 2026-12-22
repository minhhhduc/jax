use jax::_src::hardware_utils::TpuVersion;
use jax::_src::test_multiprocess::{
    get_tpu_bounds, multiprocess_supported_on_current_platform, MultiprocessTestConfig,
    MultiprocessTestOptions,
};

#[test]
fn multiprocess_test_configuration_validates_process_bounds() {
    assert_eq!(MultiprocessTestConfig::single_process().process_id, 0);
    assert!(MultiprocessTestConfig::new(2, 1).is_ok());
    assert!(MultiprocessTestConfig::new(0, 0).is_err());
    assert!(MultiprocessTestConfig::new(2, 2).is_err());

    let options = MultiprocessTestOptions {
        num_processes: Some(2),
        worker_id: 1,
        ..Default::default()
    };
    assert!(options.validate().is_ok());
    assert!(MultiprocessTestOptions {
        num_processes: Some(0),
        ..options
    }
    .validate()
    .is_err());
}

#[test]
fn multiprocess_tpu_bounds_keep_source_layout_descriptors() {
    assert_eq!(
        get_tpu_bounds(Some(TpuVersion::tpu8t), 2, 1).unwrap(),
        ("1,2,1".to_owned(), "1,1,1".to_owned())
    );
    assert_eq!(
        get_tpu_bounds(Some(TpuVersion::tpu8i), 4, 2).unwrap(),
        ("2,1,1".to_owned(), "2,1,1".to_owned())
    );
    assert!(get_tpu_bounds(None, 4, 3).is_err());
    assert!(multiprocess_supported_on_current_platform() || cfg!(windows));
}
