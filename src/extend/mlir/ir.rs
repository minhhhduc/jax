//! Port of `jax/extend/mlir/ir.py` (lightweight MLIR IR handles).

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MlirModule {
    pub text: String,
}

impl MlirModule {
    pub fn parse(text: impl Into<String>) -> Result<Self, &'static str> {
        let text = text.into();
        if text.trim().is_empty() {
            return Err("MLIR module text must be non-empty");
        }
        Ok(Self { text })
    }

    pub fn as_str(&self) -> &str {
        &self.text
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Context {
    pub allow_unregistered_dialects: bool,
}
