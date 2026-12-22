//! Contract descriptors for `jaxlib._jax.ffi`.

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum ExecutionStage {
    Instantiate = 0,
    Prepare = 1,
    Initialize = 2,
    Execute = 3,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ExecutionContext {
    stage: ExecutionStage,
    stream: i64,
    device_ordinal: i64,
}

impl ExecutionContext {
    pub const fn new(stage: ExecutionStage, stream: i64, device_ordinal: i64) -> Self {
        Self {
            stage,
            stream,
            device_ordinal,
        }
    }

    pub const fn stage(self) -> ExecutionStage {
        self.stage
    }

    pub const fn stream(self) -> i64 {
        self.stream
    }

    pub const fn device_ordinal(self) -> i64 {
        self.device_ordinal
    }
}

/// Metadata view for an opaque native FFI buffer.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Buffer {
    dtype: String,
    shape: Vec<usize>,
    writeable: bool,
}

impl Buffer {
    pub fn new(dtype: impl Into<String>, shape: Vec<usize>, writeable: bool) -> Self {
        Self {
            dtype: dtype.into(),
            shape,
            writeable,
        }
    }

    pub fn dtype(&self) -> &str {
        &self.dtype
    }

    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub const fn writeable(&self) -> bool {
        self.writeable
    }
}
