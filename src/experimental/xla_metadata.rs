//! Port of `jax/experimental/xla_metadata.py`.

use std::collections::BTreeMap;

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
pub use crate::_src::xla_metadata::*;

pub const XLA_METADATA_EXPORTS: &[&str] = &[
    "set_xla_metadata", "xla_metadata_call2", "xla_metadata_call", "fuse_limit", "must_fuse_call",
];

/// Scope the XLA fusion-boundary metadata used by the source `fuse_limit`.
pub fn fuse_limit() -> XlaMetadataGuard {
    let mut updates = BTreeMap::new();
    updates.insert("FUSE_LIMIT".to_owned(), Some("True".to_owned()));
    set_xla_metadata(updates)
}

/// Exact translation of `_must_fuse_kwargs`.
pub fn must_fuse_kwargs(
    identifier: impl ToString,
    buffering_level: Option<i64>,
    kernel_window_bounds: Option<&[i64]>,
    output_window_bounds: Option<&[i64]>,
    scoped_vmem_limit_kib: Option<i64>,
    integer_config: Option<i64>,
) -> Result<BTreeMap<String, String>, CoreIrError> {
    if integer_config.is_some()
        && (buffering_level.is_some()
            || kernel_window_bounds.is_some()
            || output_window_bounds.is_some())
    {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "integer_config cannot be set if buffering_level, kernel_window_bounds, or output_window_bounds is specified, and vice versa.",
        )));
    }
    let mut kwargs = BTreeMap::new();
    kwargs.insert("MUST_FUSE".to_owned(), identifier.to_string());
    if let Some(level) = buffering_level {
        kwargs.insert("buffering_level".to_owned(), level.to_string());
    }
    if let Some(bounds) = kernel_window_bounds {
        let s = bounds
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(",");
        kwargs.insert("kernel_window_bounds".to_owned(), s);
    }
    if let Some(bounds) = output_window_bounds {
        let s = bounds
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(",");
        kwargs.insert("output_window_bounds".to_owned(), s);
    }
    if let Some(limit) = scoped_vmem_limit_kib {
        kwargs.insert("scoped_vmem_limit_kib".to_owned(), limit.to_string());
    }
    if let Some(cfg) = integer_config {
        kwargs.insert("integer".to_owned(), cfg.to_string());
    }
    Ok(kwargs)
}

/// Apply `must_fuse` metadata for the duration of a Rust closure.
pub fn with_must_fuse<R>(
    identifier: impl ToString,
    buffering_level: Option<i64>,
    kernel_window_bounds: Option<&[i64]>,
    output_window_bounds: Option<&[i64]>,
    scoped_vmem_limit_kib: Option<i64>,
    integer_config: Option<i64>,
    f: impl FnOnce() -> R,
) -> Result<R, CoreIrError> {
    let updates = must_fuse_kwargs(
        identifier,
        buffering_level,
        kernel_window_bounds,
        output_window_bounds,
        scoped_vmem_limit_kib,
        integer_config,
    )?
    .into_iter()
    .map(|(key, value)| (key, Some(value)))
    .collect();
    let _guard = set_xla_metadata(updates);
    Ok(f())
}
