//! Port of `jax/extend/mlir/passmanager.py` (MLIR pass pipeline descriptor).

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PassManager {
    pub pipeline: String,
}

impl PassManager {
    pub fn parse(pipeline: impl Into<String>) -> Result<Self, &'static str> {
        let pipeline = pipeline.into();
        if pipeline.trim().is_empty() {
            return Err("pass pipeline must be non-empty");
        }
        Ok(Self { pipeline })
    }
}
