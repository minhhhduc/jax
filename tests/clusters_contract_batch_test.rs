use jax::_src::clusters::{
    DEFAULT_CLUSTER_EXPORT_ORDER, DEFAULT_CLUSTER_IMPORT_ORDER,
    k8s_cluster::{normalize_coordinator_port, validate_controller_kind},
    mpi4py_cluster::validate_adapter_available,
};

#[test]
fn cluster_facade_preserves_source_export_and_detection_order() {
    assert_eq!(
        DEFAULT_CLUSTER_EXPORT_ORDER,
        &[
            "ClusterEnv",
            "OmpiCluster",
            "SlurmCluster",
            "Mpi4pyCluster",
            "GkeTpuCluster",
            "GceTpuCluster",
            "K8sCluster",
        ]
    );
    assert_eq!(
        DEFAULT_CLUSTER_IMPORT_ORDER,
        &["ompi", "slurm", "mpi4py", "tpu", "gcetpu", "gketpu", ""]
    );
}

#[test]
fn k8s_contract_normalizes_ports_and_controller_kind() {
    assert_eq!(normalize_coordinator_port(None), "55527");
    assert_eq!(normalize_coordinator_port(Some("")), "55527");
    assert_eq!(normalize_coordinator_port(Some("4321")), "4321");
    assert!(validate_controller_kind("Job").is_ok());
    assert!(validate_controller_kind("Deployment").is_err());
}

#[test]
fn mpi4py_contract_reports_missing_native_adapter() {
    assert!(validate_adapter_available(true).is_ok());
    let error = validate_adapter_available(false).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("mpi4py is not available for distributed initialization")
    );
}
