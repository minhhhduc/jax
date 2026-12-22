use jax::experimental::{has_experimental_export, mosaic};
use jax::experimental::fused::FusedOptions;
use jax::experimental::jet::validate_series_lengths;
use jax::experimental::multihost_utils::{MultiHostContract, process_count};
use jax::experimental::ode::{OdeOptions, validate_time_grid};
use jax::experimental::overlap::{program_order_options, ProgramOrderOptions};
use jax::experimental::serialize_executable::{validate_serializable_state, SerializedExecutable};
use jax::experimental::thunky::{has_thunky_export, THUNKY_EXPORTS};
use jax::experimental::topologies::TopologyDescription;
use jax::experimental::transfer::TransferCall;
use jax::experimental::xla_metadata::XLA_METADATA_EXPORTS;

#[test]
fn experimental_top_level_contracts_match_source_boundaries() {
    assert!(has_experimental_export("io_callback"));
    assert!(!has_experimental_export("missing"));

    let fused = FusedOptions::new(vec!["hbm".into(), "vmem".into()]);
    assert_eq!(fused.validate_for_outputs(2).unwrap(), ["hbm", "vmem"]);
    assert!(fused.validate_for_outputs(1).is_err());

    assert_eq!(validate_series_lengths(&[2, 2]).unwrap().order, 2);
    assert!(validate_series_lengths(&[2, 1]).is_err());

    let multi = MultiHostContract::new(Some(true), true, "barrier", "failed");
    assert_eq!(multi.is_source, Some(true));
    assert!(multi.tiled && process_count() >= 1);
    assert_eq!(multi.barrier_name, "barrier");

    let options = OdeOptions::default();
    assert!(options.validate().is_ok());
    assert!(validate_time_grid(&[0.0, 1.0, 2.0]).is_ok());
    assert!(validate_time_grid(&[0.0, 0.0]).is_err());

    assert!(program_order_options(true, (true, false), vec![]).is_ok());
    assert!(program_order_options(false, (true, false), vec![]).is_err());
    let _: Option<ProgramOrderOptions> = None;

    assert!(validate_serializable_state(true, false).is_ok());
    assert!(validate_serializable_state(false, false).is_err());
    let payload = SerializedExecutable::wrap(b"contract");
    assert_eq!(payload.unwrap_verified().unwrap(), b"contract");

    assert_eq!(THUNKY_EXPORTS.len(), 18);
    assert!(has_thunky_export("all_reduce"));
    assert!(!has_thunky_export("unknown"));

    let topology = TopologyDescription::new("cpu", 4);
    assert!(topology.validate_mesh_contract(&[2, 2], &["x".into(), "y".into()], false).is_ok());
    assert!(topology.validate_mesh_contract(&[3], &["x".into()], false).is_err());

    assert_eq!(TransferCall::new(7, true), TransferCall { uuid: 7, timeout_present: true });
    assert_eq!(XLA_METADATA_EXPORTS.len(), 5);
    assert_eq!(mosaic::TpuMemorySpace::Hbm.color(), 0);
    assert_eq!(mosaic::TpuSideEffectType::SideEffecting.as_str(), "side_effecting");
    assert_eq!(mosaic::dialects::SOURCE_DIALECT_PROVIDER, "tpu");
    assert!(mosaic::dialects::is_registered("arith"));
}
