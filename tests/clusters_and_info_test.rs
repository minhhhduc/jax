use std::cell::Cell;
use std::collections::BTreeMap;

use jax::_src::clusters::{
    ClusterContext, ClusterEnv, K8sApiProvider, K8sCluster, K8sJob, K8sOwnerReference, K8sPod,
    K8sService, Mpi4pyCluster, Mpi4pyProvider, cloud_tpu_cluster, k8s_cluster, mpi4py_cluster,
};
use jax::_src::gpu_info::get_gpu_names;
use num_bigint::BigInt;

#[derive(Default)]
struct FakeK8s {
    pod: K8sPod,
    job: K8sJob,
}

impl K8sApiProvider for FakeK8s {
    fn namespace(&self) -> Result<String, jax::_src::clusters::ClusterError> {
        Ok("default".to_owned())
    }

    fn current_pod(&self, _namespace: &str) -> Result<K8sPod, jax::_src::clusters::ClusterError> {
        Ok(self.pod.clone())
    }

    fn job(
        &self,
        _namespace: &str,
        _name: &str,
    ) -> Result<K8sJob, jax::_src::clusters::ClusterError> {
        Ok(self.job.clone())
    }

    fn services(
        &self,
        _namespace: &str,
    ) -> Result<Vec<K8sService>, jax::_src::clusters::ClusterError> {
        Ok(Vec::new())
    }
}

struct K8sContext {
    env: BTreeMap<String, String>,
    api: FakeK8s,
}

impl ClusterContext for K8sContext {
    fn env(&self, name: &str) -> Option<String> {
        self.env.get(name).cloned()
    }

    fn k8s_api_provider(&self) -> Option<&dyn K8sApiProvider> {
        Some(&self.api)
    }
}

#[derive(Clone, Copy)]
struct FakeMpi4py;

impl Mpi4pyProvider for FakeMpi4py {
    fn get_coordinator_address(
        &self,
        _timeout_secs: Option<BigInt>,
        override_coordinator_port: Option<&str>,
    ) -> Result<String, jax::_src::clusters::ClusterError> {
        Ok(format!(
            "mpi-host:{}",
            override_coordinator_port.unwrap_or("4321")
        ))
    }

    fn get_process_count(&self) -> Result<BigInt, jax::_src::clusters::ClusterError> {
        Ok(BigInt::from(4_u8))
    }

    fn get_process_id(&self) -> Result<BigInt, jax::_src::clusters::ClusterError> {
        Ok(BigInt::from(2_u8))
    }

    fn get_local_process_id(&self) -> Result<Option<BigInt>, jax::_src::clusters::ClusterError> {
        Ok(Some(BigInt::from(1_u8)))
    }
}

struct MpiContext(FakeMpi4py);

impl ClusterContext for MpiContext {
    fn env(&self, _name: &str) -> Option<String> {
        None
    }

    fn mpi4py_provider(&self) -> Option<&dyn Mpi4pyProvider> {
        Some(&self.0)
    }
}

#[test]
fn cluster_env_probes_and_gpu_info_run_without_panicking() {
    let _ = k8s_cluster::is_env_present();
    assert!(k8s_cluster::coordinator_port() > 0);
    let _ = cloud_tpu_cluster::is_env_present();
    let _ = cloud_tpu_cluster::process_id();
    let _ = mpi4py_cluster::is_env_present();
    let _ = get_gpu_names();
}

#[test]
fn k8s_and_mpi4py_provider_contracts_delegate_through_adapters() {
    let mut pod_labels = BTreeMap::new();
    pod_labels.insert("job-name".to_owned(), "jax-job".to_owned());
    let pod = K8sPod {
        name: "jax-pod".to_owned(),
        labels: pod_labels,
        subdomain: Some("jaxpods".to_owned()),
        owner_references: vec![K8sOwnerReference {
            kind: "Job".to_owned(),
            name: "jax-job".to_owned(),
            controller: true,
        }],
    };
    let mut job_labels = BTreeMap::new();
    job_labels.insert(
        "jobset.sigs.k8s.io/jobset-name".to_owned(),
        "jax-set".to_owned(),
    );
    let context = K8sContext {
        env: BTreeMap::from([("JOB_COMPLETION_INDEX".to_owned(), "3".to_owned())]),
        api: FakeK8s {
            pod,
            job: K8sJob {
                name: "jax-job".to_owned(),
                labels: job_labels,
                parallelism: BigInt::from(8_u8),
            },
        },
    };
    let cluster = K8sCluster;
    assert_eq!(
        ClusterEnv::get_coordinator_address(
            &cluster,
            &context,
            Some(BigInt::from(1_u8)),
            Some("4321")
        )
        .unwrap(),
        "jax-job-0.jax-set:4321"
    );
    assert_eq!(
        ClusterEnv::get_process_count(&cluster, &context).unwrap(),
        BigInt::from(8_u8)
    );
    assert_eq!(
        ClusterEnv::get_process_id(&cluster, &context).unwrap(),
        BigInt::from(3_u8)
    );
    assert_eq!(
        ClusterEnv::get_local_process_id(&cluster, &context).unwrap(),
        None
    );

    let attempts = Cell::new(0);
    let value = k8s_cluster::retry(
        || {
            attempts.set(attempts.get() + 1);
            if attempts.get() == 2 { Ok(17) } else { Err(()) }
        },
        std::time::Duration::ZERO,
        &[std::time::Duration::ZERO],
    )
    .unwrap();
    assert_eq!(value, 17);

    let mpi_context = MpiContext(FakeMpi4py);
    let mpi = Mpi4pyCluster;
    assert!(mpi.opt_in_only_method());
    assert!(mpi.is_env_present(&mpi_context));
    assert_eq!(
        mpi.get_coordinator_address(&mpi_context, None, Some("5555"))
            .unwrap(),
        "mpi-host:5555"
    );
    assert_eq!(
        mpi.get_process_count(&mpi_context).unwrap(),
        BigInt::from(4_u8)
    );
    assert_eq!(
        mpi.get_process_id(&mpi_context).unwrap(),
        BigInt::from(2_u8)
    );
    assert_eq!(
        mpi.get_local_process_id(&mpi_context).unwrap(),
        Some(BigInt::from(1_u8))
    );
}
