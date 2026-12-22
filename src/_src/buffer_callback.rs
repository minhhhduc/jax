//! Port of `jax/_src/buffer_callback.py` (buffer callback descriptor metadata).

use std::sync::Arc;

use super::core::{CoreIrError, ShapeDtypeStruct};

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

impl BufferCallbackOptions {
    pub const fn new(has_side_effect: bool, command_buffer_compatible: bool) -> Self {
        Self {
            command_buffer_compatible,
            side_effect: has_side_effect,
        }
    }

    pub const fn has_side_effect(&self) -> bool {
        self.side_effect
    }
}

pub type BufferHostCallback = Arc<dyn Fn() -> Result<(), CoreIrError> + Send + Sync>;

pub struct BufferCallbackDescriptor {
    pub options: BufferCallbackOptions,
    result_shape_dtypes: Vec<ShapeDtypeStruct>,
    input_output_aliases: Vec<(usize, usize)>,
    callback: BufferHostCallback,
}

impl BufferCallbackDescriptor {
    pub fn result_shape_dtypes(&self) -> &[ShapeDtypeStruct] {
        &self.result_shape_dtypes
    }

    pub fn input_output_aliases(&self) -> &[(usize, usize)] {
        &self.input_output_aliases
    }

    pub fn validate_input_count(&self, input_count: usize) -> Result<(), CoreIrError> {
        for &(input, output) in &self.input_output_aliases {
            if input >= input_count {
                return Err(CoreIrError::ValueError {
                    message: format!(
                        "input_output_aliases contains the mapping '{input}:{output}' with input index {input} outside the range [0, {input_count})."
                    ),
                });
            }
        }
        Ok(())
    }

    pub fn invoke(&self) -> Result<(), CoreIrError> {
        (self.callback)()
    }
}

pub fn buffer_callback(
    callback: BufferHostCallback,
    result_shape_dtypes: Vec<ShapeDtypeStruct>,
    options: BufferCallbackOptions,
    input_output_aliases: impl IntoIterator<Item = (usize, usize)>,
) -> Result<BufferCallbackDescriptor, CoreIrError> {
    let input_output_aliases = input_output_aliases.into_iter().collect::<Vec<_>>();
    for &(input, output) in &input_output_aliases {
        if output >= result_shape_dtypes.len() {
            return Err(CoreIrError::ValueError {
                message: format!(
                    "input_output_aliases contains the mapping '{input}:{output}' with output index {output} outside the range [0, {}).",
                    result_shape_dtypes.len()
                ),
            });
        }
    }
    Ok(BufferCallbackDescriptor {
        options,
        result_shape_dtypes,
        input_output_aliases,
        callback,
    })
}
