use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use jax::_src::clusters::ompi_cluster::{
    LOCAL_PROCESS_ID, OMPI_VERSION, ORTE_URI, PROCESS_COUNT, PROCESS_ID,
};
use jax::_src::clusters::{
    ClusterContext, ClusterError, Mpi4pyProvider, OmpiCluster, default_cluster_registry,
};
use num_bigint::BigInt;

#[derive(Default)]
struct MapContext {
    values: HashMap<String, String>,
    mpi4py: Option<Arc<dyn Mpi4pyProvider>>,
}

impl MapContext {
    fn with(values: &[(&str, &str)]) -> Self {
        Self {
            values: values
                .iter()
                .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
                .collect(),
            mpi4py: None,
        }
    }
}

impl ClusterContext for MapContext {
    fn env(&self, name: &str) -> Option<String> {
        self.values.get(name).cloned()
    }

    fn mpi4py_provider(&self) -> Option<&dyn Mpi4pyProvider> {
        self.mpi4py.as_ref().map(AsRef::as_ref)
    }
}

#[derive(Clone, Copy, Debug)]
struct FakeMpi4py;

impl Mpi4pyProvider for FakeMpi4py {
    fn get_coordinator_address(
        &self,
        _timeout_secs: Option<BigInt>,
        override_coordinator_port: Option<&str>,
    ) -> Result<String, ClusterError> {
        let port = override_coordinator_port
            .filter(|port| !port.is_empty())
            .unwrap_or("4321");
        Ok(format!("mpi-host:{port}"))
    }

    fn get_process_count(&self) -> Result<BigInt, ClusterError> {
        Ok(BigInt::from(17_u8))
    }

    fn get_process_id(&self) -> Result<BigInt, ClusterError> {
        Ok(BigInt::from(3_u8))
    }

    fn get_local_process_id(&self) -> Result<Option<BigInt>, ClusterError> {
        Ok(Some(BigInt::from(2_u8)))
    }
}

#[derive(Debug, PartialEq, Eq)]
struct CoordinatorCall {
    timeout_secs: Option<BigInt>,
    override_coordinator_port: Option<String>,
}

struct SpyMpi4py {
    calls: Arc<Mutex<Vec<CoordinatorCall>>>,
    fail: bool,
}

impl SpyMpi4py {
    fn recording() -> (Self, Arc<Mutex<Vec<CoordinatorCall>>>) {
        let calls = Arc::new(Mutex::new(Vec::new()));
        (
            Self {
                calls: Arc::clone(&calls),
                fail: false,
            },
            calls,
        )
    }

    fn failing() -> Self {
        Self {
            calls: Arc::new(Mutex::new(Vec::new())),
            fail: true,
        }
    }

    fn error(method: &str) -> ClusterError {
        ClusterError::RuntimeError {
            message: format!("spy {method} failure"),
        }
    }
}

impl Mpi4pyProvider for SpyMpi4py {
    fn get_coordinator_address(
        &self,
        timeout_secs: Option<BigInt>,
        override_coordinator_port: Option<&str>,
    ) -> Result<String, ClusterError> {
        self.calls.lock().unwrap().push(CoordinatorCall {
            timeout_secs,
            override_coordinator_port: override_coordinator_port.map(str::to_owned),
        });
        if self.fail {
            Err(Self::error("coordinator"))
        } else {
            Ok("spy-host:1".to_owned())
        }
    }

    fn get_process_count(&self) -> Result<BigInt, ClusterError> {
        if self.fail {
            Err(Self::error("process_count"))
        } else {
            Ok(BigInt::from(17_u8))
        }
    }

    fn get_process_id(&self) -> Result<BigInt, ClusterError> {
        if self.fail {
            Err(Self::error("process_id"))
        } else {
            Ok(BigInt::from(3_u8))
        }
    }

    fn get_local_process_id(&self) -> Result<Option<BigInt>, ClusterError> {
        if self.fail {
            Err(Self::error("local_process_id"))
        } else {
            Ok(Some(BigInt::from(2_u8)))
        }
    }
}

fn legacy_context(uri: &str) -> MapContext {
    MapContext::with(&[
        (ORTE_URI, uri),
        (PROCESS_COUNT, "900719925474099312345"),
        (PROCESS_ID, "-7"),
        (LOCAL_PROCESS_ID, "12345678901234567890"),
    ])
}

#[test]
fn legacy_ompi_parses_ipv4_ipv6_and_python_port_rules() {
    let ipv4 = legacy_context("4096.0;tcp://10.0.0.1,10.0.0.2:34911");
    assert_eq!(
        OmpiCluster::get_coordinator_address(&ipv4, None, Some("12345")).unwrap(),
        "10.0.0.1:12345"
    );
    assert_eq!(
        OmpiCluster::get_coordinator_address(&ipv4, None, Some("")).unwrap(),
        "10.0.0.1:61441"
    );

    let ipv6 = legacy_context("-1.0;tcp6://[fe80::b9b,2620:10d:c083:150e::3000:2]:43370");
    assert_eq!(
        OmpiCluster::get_coordinator_address(&ipv6, None, None).unwrap(),
        "fe80::b9b:65535"
    );
}

#[test]
fn legacy_ompi_getters_keep_bigint_negative_and_unicode_values() {
    let context = legacy_context("1.0;tcp://127.0.0.1:9");
    assert_eq!(
        OmpiCluster::get_process_count(&context).unwrap(),
        BigInt::parse_bytes(b"900719925474099312345", 10).unwrap()
    );
    assert_eq!(
        OmpiCluster::get_process_id(&context).unwrap(),
        BigInt::from(-7_i8)
    );

    let unicode = MapContext::with(&[(PROCESS_ID, " +١_٢٣٤ ")]);
    assert_eq!(
        OmpiCluster::get_process_id(&unicode).unwrap(),
        BigInt::from(1234_u16)
    );
}

#[test]
fn legacy_ompi_reports_missing_uri_and_unparseable_uri() {
    let missing = MapContext::with(&[(PROCESS_COUNT, "1")]);
    assert_eq!(
        OmpiCluster::get_coordinator_address(&missing, None, None),
        Err(ClusterError::MissingEnvironment { variable: ORTE_URI })
    );
    let invalid = legacy_context("1.0;not-a-launcher");
    assert_eq!(
        OmpiCluster::get_coordinator_address(&invalid, None, None),
        Err(ClusterError::RuntimeError {
            message: "Could not parse coordinator IP address from Open MPI environment.".to_owned()
        })
    );
}

#[test]
fn legacy_ompi_regex_keeps_leftmost_dot_and_nonempty_capture_rules() {
    assert_eq!(
        OmpiCluster::get_coordinator_address(&legacy_context("1.0;tcp://,foo:"), None, Some("1"))
            .unwrap(),
        ",foo:1"
    );
    assert_eq!(
        OmpiCluster::get_coordinator_address(&legacy_context("1.0;tcp6://[,a]"), None, Some("2"))
            .unwrap(),
        ",a:2"
    );
    assert!(matches!(
        OmpiCluster::get_coordinator_address(
            &legacy_context("1.0;tcp://host\n,foo"),
            None,
            Some("3")
        ),
        Err(ClusterError::RuntimeError { .. })
    ));
}

#[test]
fn openmpi_five_requires_and_delegates_to_an_injected_mpi4py_provider() {
    let mut absent = MapContext::with(&[
        (OMPI_VERSION, "5.0.0"),
        (PROCESS_COUNT, "1"),
        (PROCESS_ID, "0"),
        (LOCAL_PROCESS_ID, "0"),
    ]);
    assert!(OmpiCluster::is_env_present(&absent));
    assert_eq!(
        OmpiCluster::get_process_count(&absent),
        Err(ClusterError::RuntimeError {
            message: "Open MPI 5 or newer requires mpi4py for distributed initialization."
                .to_owned()
        })
    );

    absent.mpi4py = Some(Arc::new(FakeMpi4py));
    assert_eq!(
        OmpiCluster::get_coordinator_address(&absent, None, None).unwrap(),
        "mpi-host:4321"
    );
    assert_eq!(
        OmpiCluster::get_coordinator_address(&absent, None, Some("")).unwrap(),
        "mpi-host:4321"
    );
    assert_eq!(
        OmpiCluster::get_process_count(&absent).unwrap(),
        BigInt::from(17_u8)
    );
    assert_eq!(
        OmpiCluster::get_process_id(&absent).unwrap(),
        BigInt::from(3_u8)
    );
    assert_eq!(
        OmpiCluster::get_local_process_id(&absent).unwrap(),
        Some(BigInt::from(2_u8))
    );
}

#[test]
fn openmpi_five_forwards_timeout_and_override_without_normalization() {
    let (spy, calls) = SpyMpi4py::recording();
    let mut context = MapContext::with(&[
        (OMPI_VERSION, "5.0.0"),
        (PROCESS_COUNT, "1"),
        (PROCESS_ID, "0"),
        (LOCAL_PROCESS_ID, "0"),
    ]);
    context.mpi4py = Some(Arc::new(spy));

    OmpiCluster::get_coordinator_address(&context, Some(BigInt::from(7_u8)), None).unwrap();
    OmpiCluster::get_coordinator_address(&context, None, Some("")).unwrap();
    OmpiCluster::get_coordinator_address(&context, Some(BigInt::from(-9_i8)), Some("54321"))
        .unwrap();

    assert_eq!(
        *calls.lock().unwrap(),
        vec![
            CoordinatorCall {
                timeout_secs: Some(BigInt::from(7_u8)),
                override_coordinator_port: None,
            },
            CoordinatorCall {
                timeout_secs: None,
                override_coordinator_port: Some(String::new()),
            },
            CoordinatorCall {
                timeout_secs: Some(BigInt::from(-9_i8)),
                override_coordinator_port: Some("54321".to_owned()),
            },
        ]
    );
}

#[test]
fn openmpi_five_propagates_provider_errors_for_all_getters() {
    let mut context = MapContext::with(&[
        (OMPI_VERSION, "5.0.0"),
        (PROCESS_COUNT, "1"),
        (PROCESS_ID, "0"),
        (LOCAL_PROCESS_ID, "0"),
    ]);
    context.mpi4py = Some(Arc::new(SpyMpi4py::failing()));

    assert_eq!(
        OmpiCluster::get_coordinator_address(&context, None, None),
        Err(ClusterError::RuntimeError {
            message: "spy coordinator failure".to_owned()
        })
    );
    assert_eq!(
        OmpiCluster::get_process_count(&context),
        Err(ClusterError::RuntimeError {
            message: "spy process_count failure".to_owned()
        })
    );
    assert_eq!(
        OmpiCluster::get_process_id(&context),
        Err(ClusterError::RuntimeError {
            message: "spy process_id failure".to_owned()
        })
    );
    assert_eq!(
        OmpiCluster::get_local_process_id(&context),
        Err(ClusterError::RuntimeError {
            message: "spy local_process_id failure".to_owned()
        })
    );
}

#[test]
fn openmpi_version_fallback_distinguishes_orte_from_prrte() {
    let context = MapContext::with(&[
        (OMPI_VERSION, "not-an-int"),
        (PROCESS_COUNT, "1"),
        (PROCESS_ID, "0"),
        (LOCAL_PROCESS_ID, "0"),
    ]);
    assert!(OmpiCluster::is_ompi_5(&context));

    let with_orte = MapContext::with(&[
        (OMPI_VERSION, "not-an-int"),
        (ORTE_URI, "1.0;tcp://host,other"),
        (PROCESS_COUNT, "1"),
        (PROCESS_ID, "0"),
        (LOCAL_PROCESS_ID, "0"),
    ]);
    assert!(!OmpiCluster::is_ompi_5(&with_orte));
}

#[test]
fn default_registry_uses_real_ompi_provider_in_source_order() {
    let registry = default_cluster_registry();
    assert_eq!(registry.providers()[0].name(), "ompi");
    let context = legacy_context("4096.0;tcp://host,other");
    assert!(registry.providers()[0].is_env_present(&context));
    assert_eq!(
        registry.providers()[0].get_process_id(&context).unwrap(),
        BigInt::from(-7_i8)
    );
}
