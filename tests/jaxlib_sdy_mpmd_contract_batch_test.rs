use std::collections::BTreeMap;

use jaxlib::_sdy_mpmd as sdy_mpmd;
use jaxlib::_sdy_mpmd::{
    FragmentInfo, FragmentMergeRule, FragmentOrigin, FragmentScheduleRule,
    FunctionIOShardingSpecsAndMeshes, IfrtIrProgramMemoryStats, NamedSpmdShardingSpec,
    PartitioningPhase, SplitFragmentType,
};
use jaxlib::mlir::Module;

#[test]
fn sdy_mpmd_value_contracts_preserve_defaults_and_copy_properties() {
    assert_eq!(PartitioningPhase::NONE.bits(), 0);
    assert!(
        (PartitioningPhase::IMPORT | PartitioningPhase::PARTITION)
            .contains(PartitioningPhase::IMPORT)
    );
    assert_eq!(sdy_mpmd::KEEP_TRANSFERRED as i32, 0);
    assert_eq!(sdy_mpmd::DROP_TRANSFERRED as i32, 1);

    let origin = FragmentOrigin::new("dot", 2);
    let fragment = FragmentInfo::new(
        vec![origin.clone()],
        Some(4),
        None,
        Some(SplitFragmentType::KEEP_TRANSFERRED),
        "mesh0",
    );
    assert_eq!(fragment.origins(), vec![origin]);
    assert_eq!(fragment.stage_id(), Some(4));
    assert_eq!(fragment.mesh_name(), "mesh0");

    let schedule = FragmentScheduleRule::new(vec![fragment.clone()]);
    let merge = FragmentMergeRule::new(vec![fragment.clone()], fragment.clone());
    assert_eq!(schedule.ordered_fragments(), vec![fragment.clone()]);
    assert_eq!(merge.sources(), vec![fragment.clone()]);
    assert_eq!(merge.target(), fragment);
}

#[test]
fn sharding_and_memory_descriptors_preserve_source_shapes() {
    let spec = NamedSpmdShardingSpec::new(
        "mesh0",
        vec![vec!["x".to_owned(), "y".to_owned()]],
        None,
        Some("device".to_owned()),
    );
    assert_eq!(spec.mesh_name(), "mesh0");
    assert_eq!(
        spec.tensor_spec(),
        vec![vec!["x".to_owned(), "y".to_owned()]]
    );
    assert!(spec.unreduced_axes().is_empty());
    assert_eq!(spec.memory_kind(), Some("device"));

    let io = FunctionIOShardingSpecsAndMeshes::new(vec![spec.clone()], vec![spec]);
    assert_eq!(io.input_specs().len(), 1);
    assert_eq!(io.output_specs().len(), 1);

    let stats = IfrtIrProgramMemoryStats::new(
        10,
        20,
        BTreeMap::from([(0, 30)]),
        BTreeMap::from([(0, 40)]),
        50,
        60,
    );
    assert_eq!(stats.argument_size_in_bytes(), 10);
    assert_eq!(stats.output_size_in_bytes(), 20);
    assert_eq!(stats.device_to_peak_bytes_used().get(&0), Some(&30));
    assert_eq!(stats.host_output_size_in_bytes(), 60);
}

#[test]
fn native_mpmdboundary_validates_before_rejecting_execution() {
    let module = Module {
        text: "module {}".to_owned(),
    };
    let empty_error = sdy_mpmd::apply_mpmd_partitioning(
        &module,
        "",
        &[],
        &BTreeMap::new(),
        &[],
        &[],
        &[],
        None,
        &[],
        &[],
        PartitioningPhase::ALL,
    )
    .unwrap_err();
    assert_eq!(empty_error.message, "func_name must not be empty");

    let error = sdy_mpmd::apply_mpmd_partitioning(
        &module,
        "main",
        &[("mesh0".to_owned(), vec![("x".to_owned(), 2)])],
        &BTreeMap::new(),
        &[],
        &[],
        &[],
        None,
        &[],
        &[],
        PartitioningPhase::ALL,
    )
    .unwrap_err();
    assert!(
        error
            .message
            .contains("native MLIR provider is unavailable")
    );

    let executable = sdy_mpmd::MpmdLoadedExecutable::from_native(0x42);
    assert_eq!(executable.get_raw_ptr(), 0x42);
    assert!(executable.input_layouts().is_err());
    assert!(sdy_mpmd::clone_mlir_module(&module, &[]).is_err());
}
