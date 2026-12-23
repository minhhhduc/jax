//! Port of `jax/_src/cache_key.py` (compilation cache key flag prefixes and hashing).

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::{LazyLock, Mutex};

static EXTRA_FLAG_PREFIXES: LazyLock<Mutex<Vec<String>>> = LazyLock::new(|| Mutex::new(Vec::new()));

/// XLA flags which affect diagnostics or dumping, but not the compiled result.
pub const XLA_FLAGS_TO_EXCLUDE_FROM_CACHE_KEY: &[&str] = &[
    "--xla_dump_compress_protos",
    "--xla_dump_module_metadata",
    "--xla_dump_max_hlo_modules",
    "--xla_dump_include_timestamp",
    "--xla_dump_hlo_pass_re",
    "--xla_dump_hlo_module_re",
    "--xla_dump_hlo_snapshots",
    "--xla_dump_fusion_visualization",
    "--xla_dump_hlo_as_url",
    "--xla_dump_hlo_as_proto",
    "--xla_dump_hlo_as_text",
    "--xla_dump_hlo_as_long_text",
    "--xla_dump_hlo_as_html",
    "--xla_dump_hlo_as_dot",
    "--xla_dump_to",
    "--xla_force_host_platform_device_count",
    "--xla_dump_disable_metadata",
    "--xla_dump_hlo_pipeline_re",
    "--xla_tpu_sdc_checker_streamz_metric",
    "--xla_tpu_sdc_checker_enable_sdc_event_callbacks",
    "--xla_tpu_sdc_checker_enable_coresweep_ng_callbacks",
    "--xla_tpu_sdc_checker_no_logging_if_callbacks_are_present",
    "--xla_gpu_cuda_data_dir",
    "--xla_gpu_experimental_autotune_cache_mode",
    "--xla_gpu_per_fusion_autotune_cache_dir",
    "--xla_tpu_compiler_variant",
];

pub fn add_flag_prefixes<I, S>(prefixes: I)
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    let mut guard = EXTRA_FLAG_PREFIXES.lock().unwrap_or_else(|e| e.into_inner());
    guard.extend(prefixes.into_iter().map(Into::into));
}

pub fn clear_flag_prefixes() {
    EXTRA_FLAG_PREFIXES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clear();
}

pub fn get_flag_prefixes() -> Vec<String> {
    EXTRA_FLAG_PREFIXES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}

fn is_excluded_flag(flag: &str) -> bool {
    let name = flag.split('=').next().unwrap_or(flag);
    XLA_FLAGS_TO_EXCLUDE_FROM_CACHE_KEY.contains(&name)
}

/// Return the source-compatible XLA flags that should enter a cache key.
pub fn filtered_xla_flags(flags: &[String]) -> Vec<String> {
    flags
        .iter()
        .filter(|flag| !is_excluded_flag(flag))
        .cloned()
        .collect()
}

/// Read XLA flags from the process environment and command line.
pub fn xla_flags(extra_flag_prefixes: &[String]) -> Vec<String> {
    let mut flags = Vec::new();
    for name in ["XLA_FLAGS", "LIBTPU_INIT_ARGS"] {
        if let Ok(value) = std::env::var(name) {
            flags.extend(value.split_whitespace().map(str::to_owned));
        }
    }
    flags.extend(std::env::args().filter(|arg| {
        arg.starts_with("--xla") || extra_flag_prefixes.iter().any(|prefix| arg.starts_with(prefix))
    }));
    flags.sort();
    filtered_xla_flags(&flags)
}

/// Deterministic hex cache key combining module text, target descriptor, and custom hook string.
pub fn compute_cache_key(module_text: &str, device_kind: &str, custom_hook: &str) -> String {
    let mut hasher = DefaultHasher::new();
    module_text.hash(&mut hasher);
    device_kind.hash(&mut hasher);
    custom_hook.hash(&mut hasher);
    let prefixes = get_flag_prefixes();
    for prefix in &prefixes {
        prefix.hash(&mut hasher);
    }
    for flag in xla_flags(&prefixes) {
        flag.hash(&mut hasher);
    }
    format!("{:016x}", hasher.finish())
}
