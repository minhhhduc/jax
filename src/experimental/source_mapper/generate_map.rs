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
        let mut compile_cache: Vec<(usize, Box<dyn Any>)> = Vec::new();
        let mut dumps = Vec::with_capacity(self.passes.len());
        for pass in &self.passes {
            let key = pass.compile_identity();
            if let Some(index) = compile_cache.iter().position(|(cached, _)| *cached == key) {
                dumps.push((pass.generate_dump())(compile_cache[index].1.as_ref())?);
                continue;
            }
            let result = (pass.compile_fn())(work_dir, function, args)?;
            dumps.push((pass.generate_dump())(result.as_ref())?);
            compile_cache.push((key, result));
        }
        Ok(dumps)
    }
}

pub fn generate_sourcemaps(passes: impl IntoIterator<Item = Pass>) -> SourceMapGenerator {
    SourceMapGenerator::new(passes)
}
