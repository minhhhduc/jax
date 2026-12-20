//! Port of `jax/_src/pmap.py` (`pmap` configuration options).

use crate::_src::core::{SourceError, SourceErrorClass};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PmapOptions {
    pub axis_name: Option<String>,
    pub in_axes: Option<usize>,
    pub out_axes: Option<usize>,
    pub static_broadcasted_argnums: Vec<usize>,
    pub donate_argnums: Vec<usize>,
}

impl Default for PmapOptions {
    fn default() -> Self {
        Self {
            axis_name: None,
            in_axes: Some(0),
            out_axes: Some(0),
            static_broadcasted_argnums: Vec::new(),
            donate_argnums: Vec::new(),
        }
    }
}

impl PmapOptions {
    /// Validate positional argument metadata before pmap tracing starts.
    pub fn validate(&self, num_inputs: usize) -> Result<(), SourceError> {
        for &argnum in self
            .static_broadcasted_argnums
            .iter()
            .chain(&self.donate_argnums)
        {
            if argnum >= num_inputs {
                return Err(SourceError::new(
                    SourceErrorClass::ValueError,
                    format!("argument index {argnum} out of bounds for {num_inputs} inputs"),
                ));
            }
        }
        Ok(())
    }

    /// Resolve the mapped axis size when no traced argument supplies one.
    pub fn mapped_axis_size(
        &self,
        local_device_count: usize,
        requested_axis_size: Option<usize>,
    ) -> Result<usize, SourceError> {
        let axis_size = requested_axis_size.unwrap_or(local_device_count);
        if axis_size == 0 {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                "pmap axis_size must be positive",
            ));
        }
        Ok(axis_size)
    }
}
