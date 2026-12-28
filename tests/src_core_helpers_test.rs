use std::collections::BTreeMap;

use jax::_src::array::Array;
use jax::_src::avals::F32;
use jax::_src::basearray::BaseArray;
use jax::_src::cloud_tpu_init::{
    get_tpu_library_path, is_libtpu_version_at_least, jax_force_tpu_init, parse_version,
    running_in_cloud_tpu_vm,
};
use jax::_src::earray::EArray;
use jax::_src::lazy_loader::LazyModuleSpec;
use jax::_src::tpu_info::{ChipVersion, chip_version_from_device_kind};
use jax::_src::xla_metadata::{clear_xla_metadata, current_xla_metadata, set_xla_metadata};

#[test]
fn core_helpers_behave_as_expected() {
    let ea = EArray::new(vec![2, 3], F32, vec![0.0_f32; 6]);
    assert_eq!(ea.ndim(), 2);
    assert_eq!(ea.size(), 6);
    assert_eq!(ea.len(), Some(2));
    assert!(!ea.is_empty());
    assert_eq!(ea.dtype(), F32);

    assert!(!running_in_cloud_tpu_vm());
    let _ = jax_force_tpu_init();
    let _ = get_tpu_library_path();

    let spec = LazyModuleSpec::attach("jax.scipy", ["linalg", "fft"]);
    assert_eq!(spec.dir(), &["linalg", "fft"]);
    assert!(spec.contains("fft"));
    assert!(!spec.contains("nope"));

    let v5e = chip_version_from_device_kind("TPU v5e").unwrap();
    assert_eq!(v5e, ChipVersion::TpuV5e);
    assert!(v5e.is_lite());
    assert!(!v5e.supports_megacore());
    assert_eq!(v5e.num_physical_tensor_cores_per_chip(), 1);
    assert_eq!(chip_version_from_device_kind("unknown"), None);

    assert!(current_xla_metadata().is_none());
    {
        let mut updates = BTreeMap::new();
        updates.insert("k".to_owned(), Some("v".to_owned()));
        let _g = set_xla_metadata(updates);
        assert_eq!(
            current_xla_metadata()
                .unwrap()
                .val()
                .get("k")
                .map(String::as_str),
            Some("v")
        );
        {
            let _c = clear_xla_metadata();
            assert!(current_xla_metadata().is_none());
        }
        assert_eq!(
            current_xla_metadata()
                .unwrap()
                .val()
                .get("k")
                .map(String::as_str),
            Some("v")
        );
    }
    assert!(current_xla_metadata().is_none());
}

#[test]
fn earray_frontend_contract_exposes_aval_and_storage_metadata() {
    let ea = EArray::new(vec![2, 3], F32, vec![0.0_f32; 6]);
    assert_eq!(ea.aval().shape(), &[2.into(), 3.into()]);
    assert_eq!(ea.itemsize_bits().unwrap(), 32);
    assert_eq!(ea.itemsize().unwrap(), 4);
    assert_eq!(ea.data().len(), 6);
    assert_eq!(ea.copy(), ea);
}

#[test]
fn basearray_contract_exposes_common_array_metadata() {
    let array = Array::from_host(
        jax::_src::ndarray_host::NdArrayValue::from_vec_f32(vec![1.0, 2.0, 3.0, 4.0])
            .reshape(&[2, 2])
            .unwrap(),
    );
    let view: &dyn BaseArray = &array;
    assert_eq!(view.dtype(), F32);
    assert_eq!(view.shape(), &[2, 2]);
    assert_eq!(view.ndim(), 2);
    assert_eq!(view.size(), 4);
}

#[test]
fn cloud_tpu_versions_parse_and_compare_source_prefixes() {
    assert_eq!(parse_version("0.1.2rc3").unwrap(), vec![0, 1, 2]);
    assert_eq!(parse_version("0.1.2.dev2026").unwrap(), vec![0, 1, 2]);
    assert!(is_libtpu_version_at_least("1.2.0", "1.1").unwrap());
    assert!(!is_libtpu_version_at_least("1.1", "1.2").unwrap());
    assert!(parse_version("not-a-version").is_err());
}
