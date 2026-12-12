use jax::_src::clusters::{
    CloudTpuStatus, ClusterContext, ClusterEnv, ClusterError, ClusterRegistry,
    DEFAULT_CLUSTER_IMPORT_ORDER, default_cluster_registry,
};
use num_bigint::BigInt;
use std::collections::HashMap;

#[derive(Default)]
struct MapContext {
    values: HashMap<String, String>,
    cloud_tpu: CloudTpuStatus,
}

impl MapContext {
    fn new(cloud_tpu: CloudTpuStatus) -> Self {
        Self {
            values: HashMap::new(),
            cloud_tpu,
        }
    }
}

impl ClusterContext for MapContext {
    fn env(&self, name: &str) -> Option<String> {
        self.values.get(name).cloned()
    }

    fn cloud_tpu_status(&self) -> CloudTpuStatus {
        self.cloud_tpu
    }
}

#[derive(Clone)]
struct FakeProvider {
    name: &'static str,
    present: bool,
    opt_in: bool,
}

impl ClusterEnv for FakeProvider {
    fn name(&self) -> &'static str {
        self.name
    }

    fn opt_in_only_method(&self) -> bool {
        self.opt_in
    }

    fn is_env_present(&self, _context: &dyn ClusterContext) -> bool {
        self.present
    }

    fn get_coordinator_address(
        &self,
        _context: &dyn ClusterContext,
        _timeout_secs: Option<BigInt>,
        _override_coordinator_port: Option<&str>,
    ) -> Result<String, ClusterError> {
        Ok(format!("{}:123", self.name))
    }

    fn get_process_count(&self, _context: &dyn ClusterContext) -> Result<BigInt, ClusterError> {
        Ok(BigInt::from(2_u8))
    }

    fn get_process_id(&self, _context: &dyn ClusterContext) -> Result<BigInt, ClusterError> {
        Ok(BigInt::from(1_u8))
    }

    fn get_local_process_id(
        &self,
        _context: &dyn ClusterContext,
    ) -> Result<Option<BigInt>, ClusterError> {
        Ok(Some(BigInt::from(7_u8)))
    }
}

#[test]
fn default_registry_keeps_source_import_order_and_explicit_unsupported_entries() {
    assert_eq!(
        DEFAULT_CLUSTER_IMPORT_ORDER,
        &["ompi", "slurm", "mpi4py", "tpu", "gcetpu", "gketpu", ""]
    );
    assert_eq!(
        default_cluster_registry().provider_names(),
        vec!["ompi", "slurm", "mpi4py", "tpu", "gcetpu", "gketpu", ""]
    );
}

#[test]
fn default_registry_keeps_source_class_names_separate_from_provider_keys() {
    let registry = default_cluster_registry();
    assert_eq!(
        registry
            .providers()
            .iter()
            .map(|provider| provider.source_class_name())
            .collect::<Vec<_>>(),
        vec![
            "OmpiCluster",
            "SlurmCluster",
            "Mpi4pyCluster",
            "BaseTpuCluster",
            "GceTpuCluster",
            "GkeTpuCluster",
            "K8sCluster",
        ]
    );
}

#[test]
fn source_provider_names_remain_explicitly_unavailable() {
    let registry = default_cluster_registry();
    for method in ["gcetpu", "gketpu", ""] {
        let error = registry
            .providers()
            .iter()
            .find(|provider| provider.name() == method)
            .unwrap()
            .get_process_id(&MapContext::new(CloudTpuStatus::Unknown))
            .unwrap_err();
        assert_eq!(error, ClusterError::UnsupportedProvider { name: method });
    }
}

#[test]
fn default_detection_skips_opt_in_providers_and_sets_local_id_when_cloud_absent() {
    let mut registry = ClusterRegistry::new();
    registry.register(FakeProvider {
        name: "opt-in",
        present: true,
        opt_in: true,
    });
    registry.register(FakeProvider {
        name: "normal",
        present: true,
        opt_in: false,
    });

    let result = registry
        .auto_detect_unset_distributed_params(
            &MapContext::new(CloudTpuStatus::Absent),
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
    assert_eq!(
        result,
        (
            Some("normal:123".to_owned()),
            Some(BigInt::from(2_u8)),
            Some(BigInt::from(1_u8)),
            Some(vec![BigInt::from(7_u8)])
        )
    );
}

#[test]
fn unknown_cloud_status_leaves_local_device_ids_unset() {
    let mut registry = ClusterRegistry::new();
    registry.register(FakeProvider {
        name: "normal",
        present: true,
        opt_in: false,
    });
    let result = registry
        .auto_detect_unset_distributed_params(
            &MapContext::new(CloudTpuStatus::Unknown),
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
    assert_eq!(result.3, None);
}

#[test]
fn selected_nonfunctional_provider_still_runs_source_getter_path() {
    let mut registry = ClusterRegistry::new();
    registry.register(FakeProvider {
        name: "selected",
        present: false,
        opt_in: false,
    });
    let result = registry
        .auto_detect_unset_distributed_params(
            &MapContext::new(CloudTpuStatus::Absent),
            None,
            None,
            None,
            None,
            Some("selected"),
            None,
        )
        .unwrap();
    assert_eq!(result.0, Some("selected:123".to_owned()));
}

#[test]
fn unsupported_selected_method_is_logged_and_leaves_values_unchanged() {
    let registry = default_cluster_registry();
    let result = registry
        .auto_detect_unset_distributed_params(
            &MapContext::new(CloudTpuStatus::Unknown),
            Some("provided:1".to_owned()),
            Some(BigInt::from(4_u8)),
            Some(BigInt::from(3_u8)),
            None,
            Some("missing"),
            None,
        )
        .unwrap();
    assert_eq!(
        result,
        (
            Some("provided:1".to_owned()),
            Some(BigInt::from(4_u8)),
            Some(BigInt::from(3_u8)),
            None
        )
    );
}
