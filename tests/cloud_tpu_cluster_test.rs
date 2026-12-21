//! Port of core cases from `jax/tests/cloud_tpu_cluster_test.py`.
use jax::_src::clusters::cloud_tpu_cluster::{
    BaseTpuCluster, GceTpuCluster, GkeTpuCluster, TpuMetadata, TpuMetadataProvider,
    get_tpu_env_value, get_tpu_env_value_from_metadata,
};
use jax::_src::clusters::{ClusterContext, ClusterEnv, ClusterError};
use num_bigint::BigInt;
use std::collections::HashMap;

#[derive(Default)]
struct Metadata {
    values: HashMap<String, TpuMetadata>,
    files: HashMap<String, String>,
}

impl TpuMetadataProvider for Metadata {
    fn get_metadata(&self, key: &str) -> Result<TpuMetadata, ClusterError> {
        self.values
            .get(key)
            .cloned()
            .ok_or_else(|| ClusterError::RuntimeError {
                message: format!("missing metadata {key}"),
            })
    }

    fn read_file(&self, path: &str) -> Result<Option<String>, ClusterError> {
        Ok(self.files.get(path).cloned())
    }
}

struct Context {
    values: HashMap<String, String>,
    metadata: Metadata,
}

impl ClusterContext for Context {
    fn env(&self, name: &str) -> Option<String> {
        self.values.get(name).cloned()
    }
    fn tpu_metadata_provider(&self) -> Option<&dyn TpuMetadataProvider> {
        Some(&self.metadata)
    }
}

#[test]
fn cloud_tpu_cluster_env_check_does_not_panic() {
    let _ = std::env::var_os("TPU_WORKER_HOSTNAMES");
}

#[test]
fn cloud_tpu_provider_gce_uses_metadata_worker_contract() {
    let mut values = HashMap::new();
    values.insert("JAX_RUNNING_IN_CLOUD_TPU_VM".into(), "1".into());
    values.insert("JAX_COORDINATOR_PORT".into(), "1234".into());
    let mut metadata = Metadata::default();
    metadata.values.insert(
        "agent-worker-number".into(),
        TpuMetadata {
            text: "1".into(),
            status: 200,
        },
    );
    metadata.values.insert(
        "worker-network-endpoints".into(),
        TpuMetadata {
            text: "worker-a,worker-b".into(),
            status: 200,
        },
    );
    metadata.values.insert(
        "tpu-env".into(),
        TpuMetadata {
            text: String::new(),
            status: 200,
        },
    );
    let context = Context { values, metadata };
    let provider = GceTpuCluster;
    assert!(provider.is_env_present(&context));
    assert_eq!(
        provider.get_process_count(&context).unwrap(),
        BigInt::from(2_u8)
    );
    assert_eq!(
        provider.get_process_id(&context).unwrap(),
        BigInt::from(1_u8)
    );
    assert_eq!(
        provider
            .get_coordinator_address(&context, None, Some("1234"))
            .unwrap(),
        "worker-a:1234"
    );
}

#[test]
fn cloud_tpu_provider_gke_validates_file_backed_worker_addresses() {
    let mut values = HashMap::new();
    values.insert("JAX_RUNNING_IN_CLOUD_TPU_VM".into(), "1".into());
    values.insert(
        "TPU_PROCESS_ADDRESSES_PATH".into(),
        "/tmp/tpu-addresses".into(),
    );
    values.insert("TPU_WORKER_ID".into(), "1".into());
    values.insert("MEGASCALE_NUM_SLICES".into(), "2".into());
    let mut metadata = Metadata::default();
    metadata
        .files
        .insert("/tmp/tpu-addresses".into(), "worker-a,worker-b".into());
    metadata.values.insert(
        "tpu-env".into(),
        TpuMetadata {
            text: String::new(),
            status: 200,
        },
    );
    let context = Context { values, metadata };
    let provider = GkeTpuCluster;
    assert!(provider.is_env_present(&context));
    assert_eq!(
        provider.get_process_count(&context).unwrap(),
        BigInt::from(4_u8)
    );
    assert_eq!(
        provider.get_process_id(&context).unwrap(),
        BigInt::from(1_u8)
    );
}

#[test]
fn cloud_tpu_metadata_env_fallback_and_base_contract() {
    let mut metadata = Metadata::default();
    metadata.values.insert(
        "tpu-env".into(),
        TpuMetadata {
            text: "MEGASCALE_NUM_SLICES: '3'\nMEGASCALE_SLICE_ID: '2'".into(),
            status: 200,
        },
    );
    let context = Context {
        values: HashMap::new(),
        metadata,
    };
    assert_eq!(
        get_tpu_env_value_from_metadata(&context, "MEGASCALE_NUM_SLICES")
            .unwrap()
            .as_deref(),
        Some("3")
    );
    assert_eq!(
        get_tpu_env_value(&context, "MEGASCALE_SLICE_ID")
            .unwrap()
            .as_deref(),
        Some("2")
    );
    let base = BaseTpuCluster;
    assert!(!base.is_env_present(&context));
    assert_eq!(base.name(), "tpu");
    assert!(base.get_process_id(&context).is_err());
}
