//! Port of `jax/_src/xla_transform.py` (custom HLO compiler pass registry).

use std::sync::{Arc, Mutex, OnceLock};

/// Pipeline stage at which a custom HLO module transformation executes
/// (source `PipelineStage`).
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[repr(i32)]
pub enum PipelineStage {
    PreScheduler = 0,
    PostScheduler = 1,
}

/// Callback receiving a serialized `HloModuleProto` and optionally returning
/// a modified proto.
pub type HloTransformCallback = Arc<dyn Fn(&[u8]) -> Option<Vec<u8>> + Send + Sync>;

struct RegisteredTransform {
    name: String,
    stage: PipelineStage,
    platform: String,
    callback: HloTransformCallback,
}

fn registry() -> &'static Mutex<Vec<RegisteredTransform>> {
    static REGISTRY: OnceLock<Mutex<Vec<RegisteredTransform>>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(Vec::new()))
}

/// Canonicalize an optional platform slice (defaults to `["cpu"]` when `None`).
pub fn normalize_platforms(platforms: Option<&[&str]>) -> Vec<String> {
    match platforms {
        None => vec!["cpu".to_owned()],
        Some(list) => {
            let mut out: Vec<String> = Vec::with_capacity(list.len());
            for &p in list {
                if !out.iter().any(|existing| existing == p) {
                    out.push(p.to_owned());
                }
            }
            out
        }
    }
}

/// Register a custom HLO module transformation pass for the selected platforms
/// (source `register_hlo_module_transformation`).
pub fn register_hlo_module_transformation(
    callback: HloTransformCallback,
    name: &str,
    stage: PipelineStage,
    platforms: Option<&[&str]>,
) {
    let mut guard = registry().lock().expect("xla_transform registry poisoned");
    for platform in normalize_platforms(platforms) {
        guard.push(RegisteredTransform {
            name: name.to_owned(),
            stage,
            platform,
            callback: Arc::clone(&callback),
        });
    }
}

/// Clear all registered passes matching `(name, stage, platform)`.
/// Returns `true` if at least one pass was removed (source `clear_hlo_module_transformation`).
pub fn clear_hlo_module_transformation(
    name: &str,
    stage: PipelineStage,
    platforms: Option<&[&str]>,
) -> bool {
    let targets = normalize_platforms(platforms);
    let mut guard = registry().lock().expect("xla_transform registry poisoned");
    let before = guard.len();
    guard.retain(|entry| {
        !(entry.name == name
            && entry.stage == stage
            && targets.iter().any(|t| t == &entry.platform))
    });
    guard.len() < before
}

/// Run all registered passes matching `(stage, platform)` in registration order.
pub fn run_hlo_module_transformations(
    mut proto: Vec<u8>,
    stage: PipelineStage,
    platform: &str,
) -> Vec<u8> {
    let callbacks: Vec<HloTransformCallback> = {
        let guard = registry().lock().expect("xla_transform registry poisoned");
        guard
            .iter()
            .filter(|entry| entry.stage == stage && entry.platform == platform)
            .map(|entry| Arc::clone(&entry.callback))
            .collect()
    };
    for cb in callbacks {
        if let Some(updated) = cb(&proto) {
            proto = updated;
        }
    }
    proto
}
