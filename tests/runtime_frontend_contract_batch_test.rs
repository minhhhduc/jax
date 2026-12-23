use std::collections::BTreeMap;

use jax::_src::compute_on::{check_valid_compute_type, ComputeOnOptions};
use jax::_src::layout::{Format, Layout, LayoutMode};
use jax::_src::program_order::ProgramOrderOptions;
use jax::_src::tpu_custom_call::{
    MemorySpace, TpuCustomCallContract, TpuSideEffectType,
};
use jax::_src::xla_metadata::{
    canonicalize_metadata, validate_ad_metadata, MetadataValue,
};

#[test]
fn runtime_frontend_contracts_match_source_parameters() {
    assert!(check_valid_compute_type("gpu_stream:2").is_ok());
    assert!(check_valid_compute_type("bad").is_err());
    let compute = ComputeOnOptions::new("device", ["hbm"]).unwrap();
    assert_eq!(compute.compute_type, "device");

    assert_eq!(LayoutMode::default(), LayoutMode::Auto);
    let layout = Layout::row_major(2);
    assert_eq!(layout.minor_to_major(), vec![1, 0]);
    assert!(layout.check_compatible_aval(&[2, 3]).is_ok());
    assert!(Format::<()>::new(Some(layout), None).validate().is_err());

    assert!(ProgramOrderOptions::from_strict_in_out(true, (true, false), None).is_ok());
    assert!(ProgramOrderOptions::from_strict_in_out(false, (true, false), None).is_err());

    assert_eq!(MemorySpace::ScVectorVmem.color(), 15);
    assert_eq!(TpuSideEffectType::DataflowSideEffecting.as_str(), "dataflow_side_effecting");
    assert_eq!(TpuCustomCallContract::default().serialization_format, Some(1));

    let entries = vec![
        ("z".to_owned(), MetadataValue::Bool(false)),
        ("a".to_owned(), MetadataValue::Int(4)),
    ];
    assert_eq!(
        canonicalize_metadata(&entries).unwrap(),
        vec![("a".to_owned(), "4".to_owned()), ("z".to_owned(), "false".to_owned())]
    );
    assert!(validate_ad_metadata("same").is_ok());
    assert!(validate_ad_metadata("invalid").is_err());

    let mut metadata = BTreeMap::new();
    metadata.insert("tag".to_owned(), Some("runtime".to_owned()));
    let guard = jax::_src::xla_metadata::set_xla_metadata(metadata);
    assert!(jax::_src::xla_metadata::current_xla_metadata().is_some());
    drop(guard);
    assert!(jax::_src::xla_metadata::current_xla_metadata().is_none());
}
