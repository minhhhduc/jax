//! Rust test-runner contracts for `jax/conftest.py`.

use std::collections::BTreeMap;

pub const DOCTEST_IMPORTS: &[(&str, &str)] = &[("jax", "jax"), ("lax", "jax.lax"), ("jnp", "jax.numpy"), ("np", "numpy")];

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct XdistSettings {
    pub tpu_devices: Option<usize>,
    pub cuda_devices: Option<usize>,
    pub rocm_devices: Option<usize>,
    pub oneapi_devices: Option<usize>,
}

fn worker_number(worker: &str) -> Option<usize> { worker.strip_prefix("gw")?.parse().ok() }

pub fn collection_environment(
    env: &mut BTreeMap<String, String>, worker: &str, settings: &XdistSettings,
) -> bool {
    let Some(number) = worker_number(worker) else { return false };
    if let Some(chips) = settings.tpu_devices.filter(|chips| *chips > 0) {
        env.entry("TPU_VISIBLE_CHIPS".into()).or_insert_with(|| (number % chips).to_string());
        env.entry("ALLOW_MULTIPLE_LIBTPU_LOAD".into()).or_insert_with(|| "true".into());
    } else if let Some(devices) = settings.cuda_devices.filter(|devices| *devices > 0) {
        env.entry("CUDA_VISIBLE_DEVICES".into()).or_insert_with(|| (number % devices).to_string());
    } else if let Some(devices) = settings.rocm_devices.filter(|devices| *devices > 0) {
        let selected = env.get("ROCR_VISIBLE_DEVICES").and_then(|value| {
            let tokens = value.split(',').map(str::trim).filter(|v| !v.is_empty()).collect::<Vec<_>>();
            (!tokens.is_empty()).then(|| tokens[number % tokens.len()].to_owned())
        }).unwrap_or_else(|| (number % devices).to_string());
        env.insert("ROCR_VISIBLE_DEVICES".into(), selected);
        env.insert("HIP_VISIBLE_DEVICES".into(), "0".into());
    } else if let Some(devices) = settings.oneapi_devices.filter(|devices| *devices > 0) {
        env.entry("ZE_AFFINITY_MASK".into()).or_insert_with(|| (number % devices).to_string());
    } else { return false }
    true
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ItemMetadata { pub file: Option<String>, pub line: Option<usize>, pub original_name: Option<String>, pub item_name: String, pub function_name: Option<String>, pub wrapped_name: Option<String> }

pub fn junit_properties(item: &ItemMetadata) -> BTreeMap<String, String> {
    let mut properties = BTreeMap::new();
    if let Some(file) = &item.file { properties.insert("file".into(), file.replace('\\', "/")); }
    if let Some(line) = item.line.filter(|line| *line < usize::MAX) { properties.insert("line".into(), (line + 1).to_string()); }
    let base = item.original_name.clone().filter(|name| name != &item.item_name).or_else(|| {
        let candidate = item.wrapped_name.as_deref().filter(|name| *name != "<lambda>")?;
        let function = item.function_name.as_deref();
        (item.item_name.starts_with(candidate) && (function == Some(item.item_name.as_str()) || item.item_name[candidate.len()..].chars().all(|c| c.is_ascii_digit()))).then(|| candidate.to_owned())
    });
    if let Some(base) = base.or_else(|| item.original_name.clone()) { properties.insert("base_test_name".into(), base); }
    properties
}

#[cfg(not(test))]
fn main() { println!("jax pytest contracts: {} doctest imports", DOCTEST_IMPORTS.len()); }
