//! Public facade for `jax.collect_profile`.

use std::collections::BTreeMap;

pub use crate::_src::profiler::*;

use crate::_src::core::CoreIrError;

/// Names implemented by the baseline `jax.collect_profile` script.
pub const COLLECT_PROFILE_PUBLIC_EXPORTS: &[&str] = &[
    "collect_profile",
    "main",
    "_parse_xprof_flags",
    "_strip_addresses",
    "_strip_prefix",
    "DEFAULT_NUM_TRACING_ATTEMPTS",
];
pub const GRPC_PREFIX: &str = "grpc://";
pub const DEFAULT_NUM_TRACING_ATTEMPTS: usize = 3;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum XprofValue {
    Bool(bool),
    Int(i64),
    String(String),
}

pub fn _strip_prefix(value: &str, prefix: &str) -> String {
    value.strip_prefix(prefix).unwrap_or(value).to_owned()
}

pub fn _strip_addresses(addresses: &str, prefix: &str) -> String {
    addresses
        .split(',')
        .map(|address| _strip_prefix(address, prefix))
        .collect::<Vec<_>>()
        .join(",")
}

pub fn _parse_xprof_flags(flags: &[&str]) -> Result<BTreeMap<String, XprofValue>, CoreIrError> {
    let mut parsed = BTreeMap::new();
    let mut index = 0;
    while index < flags.len() {
        let argument = flags[index];
        if !argument.starts_with("--") {
            return Err(CoreIrError::Source(crate::_src::core::SourceError::new(
                crate::_src::core::SourceErrorClass::ValueError,
                format!("Unknown positional argument encountered: {argument}"),
            )));
        }
        let mut key = &argument[2..];
        let value = if let Some((name, value)) = key.split_once('=') {
            key = name;
            index += 1;
            Some(value)
        } else if flags.get(index + 1).is_some_and(|next| !next.starts_with("--")) {
            let value = flags[index + 1];
            index += 2;
            Some(value)
        } else {
            index += 1;
            parsed.insert(key.to_owned(), XprofValue::Bool(true));
            continue;
        };
        let value = value.expect("xprof value was selected above");
        parsed.insert(key.to_owned(), parse_xprof_value(value));
    }
    Ok(parsed)
}

fn parse_xprof_value(value: &str) -> XprofValue {
    match value.to_ascii_lowercase().as_str() {
        "true" | "t" | "yes" | "y" => XprofValue::Bool(true),
        "false" | "f" | "no" | "n" => XprofValue::Bool(false),
        _ => parse_xprof_int(value)
            .map(XprofValue::Int)
            .unwrap_or_else(|| XprofValue::String(value.to_owned())),
    }
}

fn parse_xprof_int(value: &str) -> Option<i64> {
    let (negative, digits) = value
        .strip_prefix('-')
        .map_or((false, value), |digits| (true, digits));
    let (radix, digits) = if let Some(digits) = digits.strip_prefix("0x") {
        (16, digits)
    } else if let Some(digits) = digits.strip_prefix("0X") {
        (16, digits)
    } else if let Some(digits) = digits.strip_prefix("0b") {
        (2, digits)
    } else if let Some(digits) = digits.strip_prefix("0B") {
        (2, digits)
    } else if let Some(digits) = digits.strip_prefix("0o") {
        (8, digits)
    } else if let Some(digits) = digits.strip_prefix("0O") {
        (8, digits)
    } else {
        (10, digits)
    };
    i64::from_str_radix(digits, radix)
        .ok()
        .map(|value| if negative { -value } else { value })
}

pub fn has_collect_profile_export(name: &str) -> bool {
    COLLECT_PROFILE_PUBLIC_EXPORTS.contains(&name)
}

pub fn native_boundary(operation: &'static str) -> CoreIrError {
    CoreIrError::UnsupportedProvider { operation }
}
