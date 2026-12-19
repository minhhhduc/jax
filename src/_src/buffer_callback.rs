//! Port of `jax/_src/buffer_callback.py` (buffer callback descriptor metadata).

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BufferCallbackOptions {
    pub command_buffer_compatible: bool,
    pub side_effect: bool,
}

impl Default for BufferCallbackOptions {
    fn default() -> Self {
        Self {
            command_buffer_compatible: false,
            side_effect: false,
        }
    }
}
