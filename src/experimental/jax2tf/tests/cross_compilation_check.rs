//! Cross-platform StableHLO output-path contracts.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::path::PathBuf;

use crate::_src::core::CoreIrError;

use super::flax_models::{unsupported, value_error};

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Scenario {
    pub harness_name: String,
    pub on_platform: String,
    pub for_platform: String,
}

impl Scenario {
    pub fn short_name(&self) -> String {
        let mut name = self.harness_name.chars().map(|ch| {
            if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' { ch } else { '_' }
        }).collect::<String>();
        if name.len() >= 128 {
            let mut hasher = DefaultHasher::new();
            self.harness_name.hash(&mut hasher);
            name.truncate(100);
            name.push_str(&format!("{:x}", hasher.finish()));
        }
        name
    }

    pub fn output_file(&self, save_directory: &str) -> PathBuf {
        PathBuf::from(save_directory)
            .join(self.short_name())
            .join(format!("for_{}_on_{}.mlir", self.for_platform, self.on_platform))
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum IoMode { Native, GFile }

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct IoContract {
    pub mode: IoMode,
}

pub fn validate_platforms(platforms: &[&str]) -> Result<(), CoreIrError> {
    if platforms.iter().all(|platform| matches!(*platform, "cpu" | "gpu" | "tpu")) {
        Ok(())
    } else {
        Err(value_error("cross-compilation platforms must be cpu, gpu, or tpu"))
    }
}

pub fn write_and_check_harnesses() -> Result<(), CoreIrError> {
    Err(unsupported("jax2tf.tests.cross_compilation_check StableHLO cross-platform lowering"))
}
