//! Open MPI cluster environment provider.

use num_bigint::{BigInt, Sign};

use super::cluster::{ClusterContext, ClusterEnv, ClusterError, Mpi4pyProvider};
use super::slurm_cluster::parse_integer_value;

/// `OMPI_MCA_orte_hnp_uri` is set by ORTE-based Open MPI (<5).
pub const ORTE_URI: &str = "OMPI_MCA_orte_hnp_uri";
pub const OMPI_VERSION: &str = "OMPI_VERSION";
pub const PROCESS_COUNT: &str = "OMPI_COMM_WORLD_SIZE";
pub const PROCESS_ID: &str = "OMPI_COMM_WORLD_RANK";
pub const LOCAL_PROCESS_ID: &str = "OMPI_COMM_WORLD_LOCAL_RANK";

const MPI4PY_REQUIRED: &str = "Open MPI 5 or newer requires mpi4py for distributed initialization.";

#[derive(Clone, Copy, Debug, Default)]
pub struct OmpiCluster;

impl OmpiCluster {
    pub const NAME: &'static str = "ompi";

    /// Detect PRRTE/Open MPI 5 using the same environment-only source rule.
    pub fn is_ompi_5<C: ClusterContext + ?Sized>(context: &C) -> bool {
        if ![PROCESS_COUNT, PROCESS_ID, LOCAL_PROCESS_ID]
            .into_iter()
            .all(|variable| context.env(variable).is_some())
        {
            return false;
        }

        match context.env(OMPI_VERSION) {
            Some(version) => {
                let major = version
                    .split_once('.')
                    .map_or(version.as_str(), |(major, _)| major);
                match parse_integer_value(major.to_owned(), OMPI_VERSION) {
                    Ok(major) => major >= BigInt::from(5_u8),
                    Err(_) => context.env(ORTE_URI).is_none(),
                }
            }
            None => context.env(ORTE_URI).is_none(),
        }
    }

    pub fn is_env_present<C: ClusterContext + ?Sized>(context: &C) -> bool {
        context.env(ORTE_URI).is_some() || Self::is_ompi_5(context)
    }

    pub fn get_coordinator_address<C: ClusterContext + ?Sized>(
        context: &C,
        timeout_secs: Option<BigInt>,
        override_coordinator_port: Option<&str>,
    ) -> Result<String, ClusterError> {
        if Self::is_ompi_5(context) {
            return mpi4py(context)?
                .get_coordinator_address(timeout_secs, override_coordinator_port);
        }

        let orte_uri = required_env(context, ORTE_URI)?;
        let port = if let Some(port) = override_coordinator_port.filter(|port| !port.is_empty()) {
            port.to_owned()
        } else {
            let job_id_str = orte_uri
                .split_once('.')
                .map_or(orte_uri.as_str(), |(job_id, _)| job_id);
            let job_id = parse_integer_value(job_id_str.to_owned(), ORTE_URI)?;
            let divisor = BigInt::from(1_u16 << 12);
            let mut quotient = &job_id / &divisor;
            if (&job_id % &divisor).sign() == Sign::Minus {
                quotient -= 1;
            }
            let mut remainder = quotient % &divisor;
            if remainder.sign() == Sign::Minus {
                remainder += &divisor;
            }
            (remainder + BigInt::from(61440_u32)).to_string()
        };

        let launcher_ip = launcher_ip(&orte_uri).ok_or_else(|| ClusterError::RuntimeError {
            message: "Could not parse coordinator IP address from Open MPI environment.".to_owned(),
        })?;
        Ok(format!("{launcher_ip}:{port}"))
    }

    pub fn get_process_count<C: ClusterContext + ?Sized>(
        context: &C,
    ) -> Result<BigInt, ClusterError> {
        if Self::is_ompi_5(context) {
            return mpi4py(context)?.get_process_count();
        }
        parse_env_integer(context, PROCESS_COUNT)
    }

    pub fn get_process_id<C: ClusterContext + ?Sized>(context: &C) -> Result<BigInt, ClusterError> {
        if Self::is_ompi_5(context) {
            return mpi4py(context)?.get_process_id();
        }
        parse_env_integer(context, PROCESS_ID)
    }

    pub fn get_local_process_id<C: ClusterContext + ?Sized>(
        context: &C,
    ) -> Result<Option<BigInt>, ClusterError> {
        if Self::is_ompi_5(context) {
            return mpi4py(context)?.get_local_process_id();
        }
        Ok(Some(parse_env_integer(context, LOCAL_PROCESS_ID)?))
    }
}

impl ClusterEnv for OmpiCluster {
    fn name(&self) -> &'static str {
        Self::NAME
    }

    fn source_class_name(&self) -> &'static str {
        "OmpiCluster"
    }

    fn is_env_present(&self, context: &dyn ClusterContext) -> bool {
        Self::is_env_present(context)
    }

    fn get_coordinator_address(
        &self,
        context: &dyn ClusterContext,
        timeout_secs: Option<BigInt>,
        override_coordinator_port: Option<&str>,
    ) -> Result<String, ClusterError> {
        Self::get_coordinator_address(context, timeout_secs, override_coordinator_port)
    }

    fn get_process_count(&self, context: &dyn ClusterContext) -> Result<BigInt, ClusterError> {
        Self::get_process_count(context)
    }

    fn get_process_id(&self, context: &dyn ClusterContext) -> Result<BigInt, ClusterError> {
        Self::get_process_id(context)
    }

    fn get_local_process_id(
        &self,
        context: &dyn ClusterContext,
    ) -> Result<Option<BigInt>, ClusterError> {
        Self::get_local_process_id(context)
    }
}

fn mpi4py<C: ClusterContext + ?Sized>(context: &C) -> Result<&dyn Mpi4pyProvider, ClusterError> {
    context
        .mpi4py_provider()
        .ok_or_else(|| ClusterError::RuntimeError {
            message: MPI4PY_REQUIRED.to_owned(),
        })
}

fn required_env<C: ClusterContext + ?Sized>(
    context: &C,
    variable: &'static str,
) -> Result<String, ClusterError> {
    context
        .env(variable)
        .ok_or(ClusterError::MissingEnvironment { variable })
}

fn parse_env_integer<C: ClusterContext + ?Sized>(
    context: &C,
    variable: &'static str,
) -> Result<BigInt, ClusterError> {
    parse_integer_value(required_env(context, variable)?, variable)
}

/// Emulates the two leftmost, non-newline-dot regex alternatives from source.
fn launcher_ip(uri: &str) -> Option<String> {
    for (index, _) in uri.char_indices() {
        let rest = &uri[index..];
        if let Some(capture) = rest.strip_prefix("tcp://")
            && let Some(end) = capture_end(capture, |character| matches!(character, ',' | ':'))
            && end > 0
        {
            return Some(capture[..end].to_owned());
        }
        if let Some(capture) = rest.strip_prefix("tcp6://[")
            && let Some(end) = capture_end(capture, |character| matches!(character, ',' | ']'))
            && end > 0
        {
            return Some(capture[..end].to_owned());
        }
    }
    None
}

fn capture_end<F>(capture: &str, is_terminator: F) -> Option<usize>
where
    F: Fn(char) -> bool,
{
    let mut characters = capture.char_indices();
    let (_, first) = characters.next()?;
    if first == '\n' {
        return None;
    }
    for (offset, character) in characters {
        if character == '\n' {
            return None;
        }
        if is_terminator(character) {
            return Some(offset);
        }
    }
    None
}
