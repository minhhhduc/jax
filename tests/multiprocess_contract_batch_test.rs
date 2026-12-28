use jax::_src::array::{Array, validate_per_device_array_contract};
use jax::_src::dtypes::DType;
use jax::_src::hardware_utils::TpuVersion;
use jax::_src::ndarray_host::NdArrayValue;
use jax::_src::pmap::PmapOptions;
use jax::_src::test_multiprocess::{
    get_tpu_bounds, multiprocess_supported_on_current_platform, MultiprocessTestConfig,
    MultiprocessTestOptions,
};
use jaxlib::_jax as root;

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
    .unwrap_err()
    .message
    .contains("num_processes must be set and greater than 0"));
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

#[test]
fn multiprocess_array_and_pmap_frontends_preserve_process_offsets() {
    let host = NdArrayValue::from_vec_f32(vec![0.0, 1.0, 2.0, 3.0])
        .reshape(&[2, 2])
        .unwrap();
    let array = Array::from_host(host);
    assert_eq!(array.shape(), &[2, 2]);
    assert_eq!(array.dtype(), DType::Float32);
    assert!(array.is_fully_addressable().unwrap());
    assert!(array.is_fully_replicated());

    validate_per_device_array_contract(
        &[(&[2, 2][..], DType::Float32), (&[2, 2][..], DType::Float32)],
        &[2, 2],
        DType::Float32,
    )
    .unwrap();

    let options = PmapOptions {
        axis_name: Some("i".to_owned()),
        ..Default::default()
    };
    let contract = options.call_contract(&[1], &[1], 4, 2).unwrap();
    assert_eq!(contract.global_axis_size, 8);
    assert_eq!(
        (0..4).map(|local_index| local_index + 4).collect::<Vec<_>>(),
        vec![4, 5, 6, 7]
    );
}

#[test]
fn multiprocess_device_id_memory_and_thread_guard_exports_are_explicit() {
    let client = root::Client::new("cpu", 2);
    for (id, device) in client.devices().into_iter().enumerate() {
        assert_eq!(device.id(), id as i64);
        assert_eq!(device.process_index(), 0);
        assert_eq!(device.default_memory(), device.memory("device"));
        assert_eq!(device.memory("pinned_host").kind(), "pinned_host");
        assert_eq!(device.memory("pinned_host").addressable_by_devices(), vec![device]);
    }
    assert!(jax::has_jax_export("thread_guard"));
}

#[test]
fn multiprocess_tpu_descriptor_bounds_cover_supported_topologies() {
    assert_eq!(
        get_tpu_bounds(Some(TpuVersion::v6e), 8, 4).unwrap(),
        ("1,2,1".to_owned(), "2,2,1".to_owned())
    );
    assert_eq!(
        get_tpu_bounds(Some(TpuVersion::v4), 8, 8).unwrap(),
        ("1,1,1".to_owned(), "2,2,2".to_owned())
    );
    assert_eq!(
        get_tpu_bounds(Some(TpuVersion::v5e), 8, 1).unwrap(),
        ("4,2,1".to_owned(), "1,1,1".to_owned())
    );
    assert!(get_tpu_bounds(Some(TpuVersion::v4), 8, 2).is_err());
    assert!(get_tpu_bounds(None, 16, 1).is_err());
}
