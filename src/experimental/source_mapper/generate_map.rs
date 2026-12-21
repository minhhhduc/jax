//! Source-map generation orchestration for registered compiler passes.

use std::any::Any;
use std::path::Path;

use super::{Pass, SourceMapDump, SourceMapperError};

/// The Rust equivalent of the Python wrapper returned by `generate_sourcemaps`.
#[derive(Clone)]
pub struct SourceMapGenerator {
    passes: Vec<Pass>,
}

impl SourceMapGenerator {
    pub fn new(passes: impl IntoIterator<Item = Pass>) -> Self {
        Self {
            passes: passes.into_iter().collect(),
        }
    }

    pub fn passes(&self) -> &[Pass] {
        &self.passes
    }

    /// Compile each selected pass and turn its opaque result into a dump.
    pub fn generate(
        &self,
        work_dir: &Path,
        function: &dyn Any,
        args: &dyn Any,
    ) -> Result<Vec<SourceMapDump>, SourceMapperError> {
        self.passes
            .iter()
            .map(|pass| {
                let result = (pass.compile_fn())(work_dir, function, args)?;
                (pass.generate_dump())(result.as_ref())
            })
            .collect()
    }
}

pub fn generate_sourcemaps(passes: impl IntoIterator<Item = Pass>) -> SourceMapGenerator {
    SourceMapGenerator::new(passes)
}
