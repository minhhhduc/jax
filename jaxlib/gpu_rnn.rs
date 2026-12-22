//! Port of `jaxlib/gpu_rnn.py`.
pub const GPU_RNN_AVAILABLE: bool = false;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RnnDType {
    F32,
    F64,
    C64,
    C128,
}

impl RnnDType {
    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "float32" | "f32" => Ok(Self::F32),
            "float64" | "f64" => Ok(Self::F64),
            "complex64" | "c64" => Ok(Self::C64),
            "complex128" | "c128" => Ok(Self::C128),
            other => Err(format!("Unknown output type {other}")),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RnnCallContract {
    pub platform: String,
    pub backward: bool,
    pub api_version: u32,
}

impl RnnCallContract {
    pub fn target_name(&self) -> Result<String, String> {
        let prefix = match self.platform.as_str() {
            "cu" | "cudnn" => "cudnn",
            "hip" | "hipdnn" => "hipdnn",
            other => return Err(format!("unknown RNN platform {other}")),
        };
        Ok(format!(
            "{prefix}_rnn{}",
            if self.backward { "_bwd" } else { "" }
        ) + "_ffi")
    }
}

pub const GPU_RNN_PUBLIC_EXPORTS: &[&str] = &[
    "cudnn_rnn_lowering",
    "miopen_rnn_lowering",
    "cudnn_rnn_bwd_lowering",
    "miopen_rnn_bwd_lowering",
];

pub fn has_gpu_rnn_export(name: &str) -> bool {
    GPU_RNN_PUBLIC_EXPORTS.contains(&name)
}
