//! Port of `jax/_src/pallas/pallas_call.py`.

use std::collections::BTreeMap;

use crate::_src::core::{SourceError, SourceErrorClass};

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PallasCallOptions {
    pub grid: Vec<usize>,
    pub interpret: bool,
    pub debug: bool,
    /// Flattened input index -> flattened output index aliases.
    pub input_output_aliases: BTreeMap<usize, usize>,
}

impl PallasCallOptions {
    pub fn with_grid(mut self, grid: Vec<usize>) -> Self {
        self.grid = grid;
        self
    }

    pub fn total_programs(&self) -> usize {
        if self.grid.is_empty() {
            1
        } else {
            self.grid.iter().product()
        }
    }

    /// Validate the source alias contract before any backend lowering.
    pub fn validate_aliases(
        &self,
        input_count: usize,
        output_count: usize,
    ) -> Result<(), SourceError> {
        for (&input, &output) in &self.input_output_aliases {
            if input >= input_count {
                return Err(SourceError::new(
                    SourceErrorClass::ValueError,
                    format!(
                        "input_output_aliases input index {input} out of bounds for {input_count} inputs"
                    ),
                ));
            }
            if output >= output_count {
                return Err(SourceError::new(
                    SourceErrorClass::ValueError,
                    format!(
                        "input_output_aliases output index {output} out of bounds for {output_count} outputs"
                    ),
                ));
            }
        }
        Ok(())
    }
}

/// Preserve `pallas_call`'s mutually-exclusive `grid_spec` argument rules.
pub fn validate_grid_spec_exclusivity(
    grid_spec_provided: bool,
    grid: &[usize],
    in_specs_are_default: bool,
    out_specs_are_default: bool,
    scratch_shapes_are_empty: bool,
) -> Result<(), SourceError> {
    if !grid_spec_provided {
        return Ok(());
    }
    if !grid.is_empty() {
        return Err(SourceError::new(
            SourceErrorClass::ValueError,
            format!(
                "If `grid_spec` is specified, then `grid` must be `()`. It is {grid:?}"
            ),
        ));
    }
    if !in_specs_are_default {
        return Err(SourceError::new(
            SourceErrorClass::ValueError,
            "If `grid_spec` is specified, then `in_specs` must be `no_block_spec`" ,
        ));
    }
    if !out_specs_are_default {
        return Err(SourceError::new(
            SourceErrorClass::ValueError,
            "If `grid_spec` is specified, then `out_specs` must be `no_block_spec`" ,
        ));
    }
    if !scratch_shapes_are_empty {
        return Err(SourceError::new(
            SourceErrorClass::ValueError,
            "If `grid_spec` is specified, then `scratch_shapes` must be `()`" ,
        ));
    }
    Ok(())
}
