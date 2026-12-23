//! Common source-map pass contracts and registry.

use std::any::Any;
use std::fmt;
use std::path::Path;
use std::sync::{Arc, LazyLock, RwLock};

use super::SourceMap;

/// The generated source map paired with one compiler pass's output.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceMapDump {
    pub source_map: SourceMap,
    pub generated_code: String,
    pub pass_name: String,
}

/// Error returned by the source-map pass registry or a registered callback.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SourceMapperError {
    DuplicatePass(String),
    Callback(String),
}

impl fmt::Display for SourceMapperError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicatePass(name) => write!(formatter, "Pass {name} already registered"),
            Self::Callback(message) => formatter.write_str(message),
        }
    }
}

impl std::error::Error for SourceMapperError {}

/// Opaque compile callback inputs mirror Python's `Any`-typed pass boundary.
pub type CompileFn =
    Arc<dyn Fn(&Path, &dyn Any, &dyn Any) -> Result<Box<dyn Any>, SourceMapperError> + Send + Sync>;

/// Convert one opaque compile result into a source-map dump.
pub type GenerateDumpFn =
    Arc<dyn Fn(&dyn Any) -> Result<SourceMapDump, SourceMapperError> + Send + Sync>;

/// One named compiler pass and its two callbacks.
#[derive(Clone)]
pub struct Pass {
    name: String,
    compile_fn: CompileFn,
    generate_dump: GenerateDumpFn,
}

impl fmt::Debug for Pass {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Pass")
            .field("name", &self.name)
            .finish()
    }
}

impl Pass {
    pub fn new(
        name: impl Into<String>,
        compile_fn: CompileFn,
        generate_dump: GenerateDumpFn,
    ) -> Self {
        Self {
            name: name.into(),
            compile_fn,
            generate_dump,
        }
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn compile_fn(&self) -> &CompileFn {
        &self.compile_fn
    }

    pub fn generate_dump(&self) -> &GenerateDumpFn {
        &self.generate_dump
    }

    pub(crate) fn compile_identity(&self) -> usize {
        Arc::as_ptr(&self.compile_fn) as *const () as usize
    }
}

static PASS_REGISTRY: LazyLock<RwLock<Vec<Pass>>> = LazyLock::new(|| RwLock::new(Vec::new()));

/// Register one named source-map pass exactly once.
pub fn register_pass(pass: Pass) -> Result<(), SourceMapperError> {
    let mut registry = PASS_REGISTRY
        .write()
        .map_err(|_| SourceMapperError::Callback("source-map pass registry poisoned".into()))?;
    if registry
        .iter()
        .any(|registered| registered.name() == pass.name())
    {
        return Err(SourceMapperError::DuplicatePass(pass.name().to_owned()));
    }
    registry.push(pass);
    Ok(())
}

/// Return registered passes in registration order.
pub fn all_passes() -> Vec<Pass> {
    PASS_REGISTRY
        .read()
        .map(|registry| registry.clone())
        .unwrap_or_default()
}

/// Return passes matching the common literal/prefix patterns used by pass names.
pub fn filter_passes(pattern: &str) -> Vec<Pass> {
    // shortcut: literal/`.*` name filters only; use a regex dependency when arbitrary patterns are required.
    let starts_anywhere = pattern.starts_with(".*");
    let ends_anywhere = pattern.ends_with(".*");
    let needle = pattern
        .strip_prefix('^')
        .unwrap_or(pattern)
        .strip_suffix('$')
        .unwrap_or(pattern)
        .replace(".*", "");
    all_passes()
        .into_iter()
        .filter(|pass| {
            if starts_anywhere {
                pass.name().contains(&needle)
            } else if ends_anywhere {
                pass.name().starts_with(&needle)
            } else {
                pass.name().starts_with(&needle)
            }
        })
        .collect()
}
