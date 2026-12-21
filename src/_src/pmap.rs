//! Port of `jax/_src/pmap.py` (`pmap` configuration options).

use std::collections::BTreeSet;

use jaxlib::pjrt_client::PjrtDevice;

use crate::_src::api_util::rebase_donate_argnums;
use crate::_src::core::{SourceError, SourceErrorClass};

#[derive(Debug, Clone)]
pub struct PmapOptions {
    pub axis_name: Option<String>,
    pub in_axes: Option<usize>,
    pub out_axes: Option<usize>,
    pub static_broadcasted_argnums: Vec<usize>,
    pub donate_argnums: Vec<usize>,
    pub devices: Option<Vec<PjrtDevice>>,
    pub backend: Option<String>,
    pub axis_size: Option<usize>,
}

impl Default for PmapOptions {
    fn default() -> Self {
        Self {
            axis_name: None,
            in_axes: Some(0),
            out_axes: Some(0),
            static_broadcasted_argnums: Vec::new(),
            donate_argnums: Vec::new(),
            devices: None,
            backend: None,
            axis_size: None,
        }
    }
}

/// Validated pmap metadata passed to the shard-map/native lowering boundary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PmapCallContract {
    pub axis_name: String,
    pub in_axes: Option<usize>,
    pub out_axes: Option<usize>,
    pub global_axis_size: usize,
    pub donated_invars: Vec<bool>,
    pub backend: Option<String>,
    pub device_count: Option<usize>,
}

impl PmapOptions {
    /// Validate positional argument metadata before pmap tracing starts.
    pub fn validate(&self, num_inputs: usize) -> Result<(), SourceError> {
        if self.devices.as_ref().is_some_and(|devices| devices.is_empty()) {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                "'devices' argument to pmap must be non-empty, or None.",
            ));
        }
        if self.axis_size == Some(0) {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                "pmap axis_size must be positive",
            ));
        }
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

    /// Build the complete frontend descriptor for one pmap invocation.
    pub fn call_contract(
        &self,
        input_ranks: &[usize],
        output_ranks: &[usize],
        local_axis_size: usize,
        process_count: usize,
    ) -> Result<PmapCallContract, SourceError> {
        self.validate(input_ranks.len())?;
        self.validate_axes(input_ranks, output_ranks)?;
        let global_axis_size = self.global_axis_size(
            local_axis_size,
            process_count,
            self.axis_size,
        )?;
        Ok(PmapCallContract {
            axis_name: self
                .axis_name
                .clone()
                .unwrap_or_else(|| "_internal_pmap_axis_name".to_owned()),
            in_axes: self.in_axes,
            out_axes: self.out_axes,
            global_axis_size,
            donated_invars: self.donation_mask(input_ranks.len())?,
            backend: self.backend.clone(),
            device_count: self.devices.as_ref().map(Vec::len),
        })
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

    /// Resolve an explicit `axis_size` option against the inferred local size.
    pub fn effective_axis_size(&self, local_axis_size: usize) -> Result<usize, SourceError> {
        self.mapped_axis_size(local_axis_size, self.axis_size)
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

    /// Validate scalar `in_axes`/`out_axes` specs after they are broadcast to
    /// the flattened input and output avals.
    pub fn validate_axes(
        &self,
        input_ranks: &[usize],
        output_ranks: &[usize],
    ) -> Result<(), SourceError> {
        validate_axis_spec(self.in_axes, input_ranks, "in_axes")?;
        validate_axis_spec(self.out_axes, output_ranks, "out_axes")
    }
}

fn validate_axis_spec(axis: Option<usize>, ranks: &[usize], name: &str) -> Result<(), SourceError> {
    let Some(axis) = axis else {
        return Ok(());
    };
    for (index, &rank) in ranks.iter().enumerate() {
        if axis >= rank {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                format!(
                    "pmap {name} axis {axis} is out of bounds for argument {index} with rank {rank}"
                ),
            ));
        }
    }
    Ok(())
}
