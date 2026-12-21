//! Port of `jax/experimental/profiler.py`.

use std::path::Path;
use std::sync::{Arc, LazyLock, RwLock};

pub use crate::_src::profiler::*;

pub type ProfiledInstructionsProvider =
    Arc<dyn Fn(&Path) -> Result<Vec<u8>, String> + Send + Sync + 'static>;

static PROFILED_INSTRUCTIONS_PROVIDER: LazyLock<RwLock<Option<ProfiledInstructionsProvider>>> =
    LazyLock::new(|| RwLock::new(None));

pub fn set_profiled_instructions_provider(provider: Option<ProfiledInstructionsProvider>) {
    *PROFILED_INSTRUCTIONS_PROVIDER
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner()) = provider;
}

/// Forward the experimental API to a native profiler provider.
pub fn get_profiled_instructions_proto(tensorboard_dir: &str) -> Result<Vec<u8>, String> {
    if tensorboard_dir.trim().is_empty() {
        return Err("tensorboard_dir must not be empty".into());
    }
    let provider = PROFILED_INSTRUCTIONS_PROVIDER
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .clone()
        .ok_or_else(|| "native profiled-instructions provider is not registered".to_owned())?;
    provider(Path::new(tensorboard_dir))
}
