//! Port of `jax/_src/pmap.py` (`pmap` configuration options).

use std::collections::BTreeSet;

use crate::_src::api_util::rebase_donate_argnums;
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
        rebase_donate_argnums(&self.donate_argnums, &self.static_broadcasted_argnums)?;
        Ok(())
    }

    /// Return the donation mask on the dynamic arguments left after static
    /// broadcasted arguments have been stripped.
    pub fn donation_mask(&self, num_inputs: usize) -> Result<Vec<bool>, SourceError> {
        self.validate(num_inputs)?;
        let static_count = self
            .static_broadcasted_argnums
            .iter()
            .copied()
            .collect::<BTreeSet<_>>()
            .len();
        let rebased = rebase_donate_argnums(
            &self.donate_argnums,
            &self.static_broadcasted_argnums,
        )?;
        let mut donated = vec![false; num_inputs - static_count];
        for argnum in rebased {
            donated[argnum] = true;
        }
        Ok(donated)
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

    /// Resolve the global mapped size using the source single-/multi-process
    /// rules before device selection begins.
    pub fn global_axis_size(
        &self,
        local_axis_size: usize,
        process_count: usize,
        requested_axis_size: Option<usize>,
    ) -> Result<usize, SourceError> {
        if local_axis_size == 0 || process_count == 0 {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                "pmap requires at least one local device and process",
            ));
        }
        if let Some(axis_size) = requested_axis_size {
            if axis_size == 0 {
                return Err(SourceError::new(
                    SourceErrorClass::ValueError,
                    "pmap axis_size must be positive",
                ));
            }
            if process_count == 1 && axis_size != local_axis_size {
                return Err(SourceError::new(
                    SourceErrorClass::ValueError,
                    format!(
                        "Specified axis_size {axis_size} doesn't match received axis_size {local_axis_size}."
                    ),
                ));
            }
            return Ok(axis_size);
        }
        local_axis_size.checked_mul(process_count).ok_or_else(|| {
            SourceError::new(
                SourceErrorClass::OverflowError,
                "pmap global axis_size overflow",
            )
        })
    }
}
