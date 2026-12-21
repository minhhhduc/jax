//! Port of `jax/experimental/source_mapper/` (source map table builder/lookup).

use std::collections::BTreeMap;

pub use common::{
    CompileFn, GenerateDumpFn, Pass, SourceMapDump, SourceMapperError, all_passes, filter_passes,
    register_pass,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceMapEntry {
    pub file: String,
    pub line: usize,
    pub column: usize,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SourceMap {
    entries: BTreeMap<String, SourceMapEntry>,
}

impl SourceMap {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, symbol: impl Into<String>, entry: SourceMapEntry) {
        self.entries.insert(symbol.into(), entry);
    }

    pub fn get(&self, symbol: &str) -> Option<&SourceMapEntry> {
        self.entries.get(symbol)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

pub mod common;
pub mod generate_map;
pub mod hlo;
pub mod jaxpr;
pub mod mlir;
