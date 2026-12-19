//! Port of `jax/_src/numpy/array_api_metadata.py`.

use std::collections::BTreeMap;

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;

/// Array API specification version advertised by JAX 0.12.1.
pub const ARRAY_API_VERSION: &str = "2025.12";

/// Validate an optional requested Array API version.
pub fn check_api_version(api_version: Option<&str>) -> Result<(), CoreIrError> {
    if let Some(v) = api_version
        && v != ARRAY_API_VERSION
    {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!("{v:?} is not available; available versions are: [{ARRAY_API_VERSION:?}]"),
        )));
    }
    Ok(())
}

/// Metadata matching `jax._src.numpy.array_api_metadata.ArrayNamespaceInfo`.
#[derive(Clone, Copy, Debug, Default)]
pub struct ArrayNamespaceInfo;

impl ArrayNamespaceInfo {
    /// Return Array API capability flags.
    pub fn capabilities(&self) -> BTreeMap<&'static str, CapabilityValue> {
        let mut map = BTreeMap::new();
        map.insert("boolean indexing", CapabilityValue::Bool(false));
        map.insert("data-dependent shapes", CapabilityValue::Bool(false));
        map.insert("max dimensions", CapabilityValue::Int(64));
        map
    }

    /// Return default dtypes for each Array API kind.
    pub fn default_dtypes(&self, enable_x64: bool) -> BTreeMap<&'static str, DType> {
        let mut map = BTreeMap::new();
        if enable_x64 {
            map.insert("real floating", DType::Float64);
            map.insert("complex floating", DType::Complex128);
            map.insert("integral", DType::Int64);
            map.insert("indexing", DType::Int64);
        } else {
            map.insert("real floating", DType::Float32);
            map.insert("complex floating", DType::Complex64);
            map.insert("integral", DType::Int32);
            map.insert("indexing", DType::Int32);
        }
        map
    }

    /// Return supported Array API dtypes, optionally filtered by `enable_x64`.
    pub fn dtypes(&self, enable_x64: bool) -> Vec<DType> {
        let mut out = vec![
            DType::Bool,
            DType::Int8,
            DType::Int16,
            DType::Int32,
            DType::Uint8,
            DType::Uint16,
            DType::Uint32,
            DType::Float32,
            DType::Complex64,
        ];
        if enable_x64 {
            out.extend([DType::Int64, DType::Uint64, DType::Float64, DType::Complex128]);
        }
        out
    }
}

/// Capability value stored in [`ArrayNamespaceInfo::capabilities`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CapabilityValue {
    Bool(bool),
    Int(i64),
}

/// Return a fresh [`ArrayNamespaceInfo`] (source `__array_namespace_info__`).
pub fn array_namespace_info() -> ArrayNamespaceInfo {
    ArrayNamespaceInfo
}
