//! Slurm cluster environment provider.

use num_bigint::{BigInt, Sign};
use unicode_general_category::{GeneralCategory, get_general_category};

use super::cluster::{ClusterContext, ClusterEnv, ClusterError};

pub const JOBID_PARAM: &str = "SLURM_JOB_ID";
pub const NODE_LIST: &str = "SLURM_STEP_NODELIST";
pub const PROCESS_COUNT: &str = "SLURM_NTASKS";
pub const PROCESS_ID: &str = "SLURM_PROCID";
pub const LOCAL_PROCESS_ID: &str = "SLURM_LOCALID";
pub const NUM_NODES: &str = "SLURM_STEP_NUM_NODES";

#[derive(Clone, Copy, Debug, Default)]
pub struct SlurmCluster;

impl SlurmCluster {
    pub const NAME: &'static str = "slurm";

    pub fn is_env_present<C: ClusterContext + ?Sized>(context: &C) -> bool {
        [
            JOBID_PARAM,
            NODE_LIST,
            PROCESS_COUNT,
            PROCESS_ID,
            LOCAL_PROCESS_ID,
        ]
        .into_iter()
        .all(|variable| context.env(variable).is_some())
    }

    pub fn get_coordinator_address<C: ClusterContext + ?Sized>(
        context: &C,
        _timeout_secs: Option<BigInt>,
        override_coordinator_port: Option<&str>,
    ) -> Result<String, ClusterError> {
        let port = if let Some(port) = override_coordinator_port.filter(|port| !port.is_empty()) {
            port.to_owned()
        } else {
            let job_id = parse_integer(context, JOBID_PARAM)?;
            let modulus = BigInt::from(1_u16 << 12);
            let mut remainder = job_id % &modulus;
            if remainder.sign() == Sign::Minus {
                remainder += &modulus;
            }
            (remainder + BigInt::from(65535_u32 - (1_u32 << 12) + 1)).to_string()
        };

        let node_list = required_env(context, NODE_LIST)?;
        Ok(format!("{}:{port}", first_hostname(&node_list)))
    }

    pub fn get_process_count<C: ClusterContext + ?Sized>(
        context: &C,
    ) -> Result<BigInt, ClusterError> {
        parse_integer(context, PROCESS_COUNT)
    }

    pub fn get_process_id<C: ClusterContext + ?Sized>(context: &C) -> Result<BigInt, ClusterError> {
        parse_integer(context, PROCESS_ID)
    }

    pub fn get_local_process_id<C: ClusterContext + ?Sized>(
        context: &C,
    ) -> Result<Option<BigInt>, ClusterError> {
        Ok(Some(parse_integer(context, LOCAL_PROCESS_ID)?))
    }
}

impl ClusterEnv for SlurmCluster {
    fn name(&self) -> &'static str {
        Self::NAME
    }

    fn source_class_name(&self) -> &'static str {
        "SlurmCluster"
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

fn required_env<C: ClusterContext + ?Sized>(
    context: &C,
    variable: &'static str,
) -> Result<String, ClusterError> {
    context
        .env(variable)
        .ok_or(ClusterError::MissingEnvironment { variable })
}

fn parse_integer<C: ClusterContext + ?Sized>(
    context: &C,
    variable: &'static str,
) -> Result<BigInt, ClusterError> {
    let value = required_env(context, variable)?;
    parse_integer_value(value, variable)
}

/// Parse a Python decimal `int()` value from an environment string.
///
/// This is shared by providers because their environment-backed integer
/// fields have the same Python syntax and error behavior.
pub(super) fn parse_integer_value(
    value: String,
    variable: &'static str,
) -> Result<BigInt, ClusterError> {
    let trimmed = value.trim();
    let (negative, digits) = if let Some(digits) = trimmed.strip_prefix('-') {
        (true, digits)
    } else if let Some(digits) = trimmed.strip_prefix('+') {
        (false, digits)
    } else {
        (false, trimmed)
    };
    let mut normalized = String::with_capacity(digits.len());
    let mut previous_was_digit = false;
    let mut saw_digit = false;
    for character in digits.chars() {
        if let Some(digit) = decimal_digit(character) {
            normalized.push(char::from(b'0' + digit as u8));
            previous_was_digit = true;
            saw_digit = true;
        } else if character == '_' && previous_was_digit {
            previous_was_digit = false;
        } else {
            return Err(ClusterError::InvalidInteger { variable, value });
        }
    }
    if !saw_digit || !previous_was_digit {
        return Err(ClusterError::InvalidInteger { variable, value });
    }
    let Some(mut parsed) = BigInt::parse_bytes(normalized.as_bytes(), 10) else {
        return Err(ClusterError::InvalidInteger { variable, value });
    };
    if negative {
        parsed = -parsed;
    }
    Ok(parsed)
}

/// Python accepts every Unicode decimal digit (`Nd`) and maps each ten-code
/// point decimal block to 0 through 9. Unicode 15 has adjacent decimal blocks
/// in the mathematical digit sets, so the offset is reduced modulo ten after
/// finding the start of the contiguous `Nd` run. This stays complete for the
/// pinned Unicode data without a hand-maintained subset of scripts.
fn decimal_digit(character: char) -> Option<u32> {
    if get_general_category(character) != GeneralCategory::DecimalNumber {
        return None;
    }
    let value = character as u32;
    let mut block_start = value;
    while block_start > 0 {
        let previous = char::from_u32(block_start - 1)?;
        if get_general_category(previous) != GeneralCategory::DecimalNumber {
            break;
        }
        block_start -= 1;
    }
    Some((value - block_start) % 10)
}

fn first_hostname(node_list: &str) -> String {
    let delimiter = node_list
        .char_indices()
        .find(|(_, character)| *character == ',' || *character == '[')
        .map_or(node_list.len(), |(index, _)| index);
    if delimiter == node_list.len() || node_list.as_bytes()[delimiter] == b',' {
        return node_list[..delimiter].to_owned();
    }

    let prefix = &node_list[..delimiter];
    let suffix = &node_list[delimiter + 1..];
    let suffix_end = suffix
        .char_indices()
        .find(|(_, character)| *character == ',' || *character == '-')
        .map_or(suffix.len(), |(index, _)| index);
    format!("{prefix}{}", &suffix[..suffix_end])
}
