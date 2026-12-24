//! Partitioned JIT (`pjit`) specification and staged lowering/compilation
//! (upstream `jax/_src/pjit.py`).

use std::collections::BTreeSet;

use jaxlib::pjrt_client::{PjrtClient, PjrtDevice};

use crate::_src::api_util::rebase_donate_argnums;
use crate::_src::compiler::{CompileOptions, CompilerError};
use crate::_src::core::{CoreIrError, Inline, Jaxpr, SourceError, SourceErrorClass};
use crate::_src::sharding::Sharding;
use crate::_src::stages::{Compiled, Lowered};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

/// Validate strict `pjit` sharding annotations against flattened aval shapes.
/// `None` represents the source `UNSPECIFIED` sentinel.
pub fn validate_aval_shardings(
    shardings: &[Option<&dyn Sharding>],
    aval_shapes: &[&[usize]],
    names: &[&str],
    what_aval: &str,
) -> Result<(), CoreIrError> {
    if shardings.len() != aval_shapes.len() || shardings.len() != names.len() {
        return Err(value_error(format!(
            "{what_aval} sharding metadata must have matching lengths: shardings={}, avals={}, names={}",
            shardings.len(),
            aval_shapes.len(),
            names.len()
        )));
    }
    for ((sharding, shape), name) in shardings.iter().zip(aval_shapes).zip(names) {
        let Some(sharding) = sharding else {
            continue;
        };
        let name_suffix = if name.is_empty() {
            String::new()
        } else {
            format!(" with rusttree key path {name}")
        };
        sharding.shard_shape(shape).map_err(|error| {
            value_error(format!(
                "One of {what_aval}{name_suffix} is incompatible with its sharding annotation: {error}"
            ))
        })?;
    }
    Ok(())
}

/// Front-end arguments normalized before a `jit`/`pjit` call is traced.
///
/// This is the Rust contract equivalent of the source `PjitInfo` fields that
/// affect argument selection and placement. The lowering options remain
/// separate because static arguments are removed before the lowered `Jaxpr`
/// reaches [`pjit_lower`].
#[derive(Clone, Debug)]
pub struct PjitFrontendOptions {
    pub static_argnums: Vec<usize>,
    pub static_argnames: Vec<String>,
    pub donate_argnums: Vec<usize>,
    pub donate_argnames: Vec<String>,
    pub keep_unused: bool,
    pub inline: Inline,
    pub device: Option<PjrtDevice>,
    pub backend: Option<String>,
}

impl Default for PjitFrontendOptions {
    fn default() -> Self {
        Self {
            static_argnums: Vec::new(),
            static_argnames: Vec::new(),
            donate_argnums: Vec::new(),
            donate_argnames: Vec::new(),
            keep_unused: false,
            inline: Inline::Auto,
            device: None,
            backend: None,
        }
    }
}

impl PjitFrontendOptions {
    /// Validate source argument and placement contracts before tracing.
    pub fn validate(
        &self,
        num_inputs: usize,
        in_shardings_specified: bool,
        out_shardings_specified: bool,
    ) -> Result<(), CoreIrError> {
        for (name, argnums) in [
            ("static_argnums", &self.static_argnums),
            ("donate_argnums", &self.donate_argnums),
        ] {
            for &argnum in argnums {
                if argnum >= num_inputs {
                    return Err(value_error(format!(
                        "{name} entry {argnum} out of bounds for {num_inputs} inputs"
                    )));
                }
            }
        }

        rebase_donate_argnums(&self.donate_argnums, &self.static_argnums)
            .map_err(CoreIrError::Source)?;

        let static_names = self.static_argnames.iter().collect::<BTreeSet<_>>();
        let donate_names = self.donate_argnames.iter().collect::<BTreeSet<_>>();
        if let Some(name) = static_names.intersection(&donate_names).next() {
            return Err(value_error(format!(
                "static_argnames and donate_argnames cannot intersect. Argument name {name} appears in both"
            )));
        }

        if self.device.is_some() && self.backend.is_some() {
            return Err(value_error(format!(
                "can't specify both a device and a backend, got device={:?} and backend={:?}",
                self.device, self.backend
            )));
        }
        if self.device.is_some() || self.backend.is_some() {
            if in_shardings_specified {
                return Err(value_error(
                    "If backend or device is specified on jit, then in_shardings should not be specified.",
                ));
            }
            if out_shardings_specified {
                return Err(value_error(
                    "If backend or device is specified on jit, then out_shardings should not be specified.",
                ));
            }
        }
        Ok(())
    }

    /// Return the donation mask after static positional arguments are removed.
    pub fn dynamic_donation_mask(&self, num_inputs: usize) -> Result<Vec<bool>, CoreIrError> {
        self.validate(num_inputs, false, false)?;
        let static_set = self.static_argnums.iter().copied().collect::<BTreeSet<_>>();
        let rebased = rebase_donate_argnums(&self.donate_argnums, &self.static_argnums)
            .map_err(CoreIrError::Source)?;
        let mut donated = vec![false; num_inputs - static_set.len()];
        for argnum in rebased {
            donated[argnum] = true;
        }
        Ok(donated)
    }
}

/// Configuration metadata for a partitioned `pjit` computation.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct PjitOptions {
    pub in_shardings_count: Option<usize>,
    pub out_shardings_count: Option<usize>,
    pub donate_argnums: Vec<usize>,
}

impl PjitOptions {
    /// Validate `donate_argnums` against `num_inputs` and optional sharding counts.
    pub fn validate(&self, num_inputs: usize, num_outputs: usize) -> Result<(), CoreIrError> {
        if let Some(in_count) = self.in_shardings_count
            && in_count != num_inputs
        {
            return Err(value_error(format!(
                "in_shardings length {in_count} does not match input count {num_inputs}"
            )));
        }
        if let Some(out_count) = self.out_shardings_count
            && out_count != num_outputs
        {
            return Err(value_error(format!(
                "out_shardings length {out_count} does not match output count {num_outputs}"
            )));
        }
        for &argnum in &self.donate_argnums {
            if argnum >= num_inputs {
                return Err(value_error(format!(
                    "donate_argnums entry {argnum} out of bounds for {num_inputs} inputs"
                )));
            }
        }
        Ok(())
    }

    /// Return the source donation mask after validating all donated indices.
    pub fn donation_mask(&self, num_inputs: usize) -> Result<Vec<bool>, CoreIrError> {
        let mut donated = vec![false; num_inputs];
        for &argnum in &self.donate_argnums {
            if argnum >= num_inputs {
                return Err(value_error(format!(
                    "donate_argnums entry {argnum} out of bounds for {num_inputs} inputs"
                )));
            }
            donated[argnum] = true;
        }
        Ok(donated)
    }

    /// Return the donation mask after static positional arguments are removed.
    ///
    /// `pjit` rebases donation indices onto the dynamic argument list before
    /// tracing; a donated static argument is therefore a source error rather
    /// than a silently ignored donation.
    pub fn donation_mask_after_static(
        &self,
        num_inputs: usize,
        static_argnums: &[usize],
    ) -> Result<Vec<bool>, CoreIrError> {
        let static_set: BTreeSet<usize> = static_argnums.iter().copied().collect();
        for &argnum in &static_set {
            if argnum >= num_inputs {
                return Err(value_error(format!(
                    "static_argnums entry {argnum} out of bounds for {num_inputs} inputs"
                )));
            }
        }
        for &argnum in &self.donate_argnums {
            if argnum >= num_inputs {
                return Err(value_error(format!(
                    "donate_argnums entry {argnum} out of bounds for {num_inputs} inputs"
                )));
            }
        }
        let rebased = rebase_donate_argnums(&self.donate_argnums, static_argnums)
            .map_err(CoreIrError::Source)?;
        let mut donated = vec![false; num_inputs - static_set.len()];
        for argnum in rebased {
            donated[argnum] = true;
        }
        Ok(donated)
    }
}

/// Lower a `Jaxpr` under validated [`PjitOptions`] to a [`Lowered`] StableHLO stage.
pub fn pjit_lower(
    module_name: impl Into<String>,
    jaxpr: &Jaxpr,
    options: &PjitOptions,
) -> Result<Lowered, CoreIrError> {
    // Constants are expanded with their own default shardings by the native
    // lowering path; user `in_shardings` describe only dynamic invars.
    let num_inputs = jaxpr.invars().read().expect("invars lock poisoned").len();
    let num_outputs = jaxpr.outvars().read().expect("outvars lock poisoned").len();
    options.validate(num_inputs, num_outputs)?;
    Lowered::from_jaxpr(module_name, jaxpr)
}

/// Lower and compile a `Jaxpr` under validated [`PjitOptions`] on `client`.
pub fn pjit_compile(
    client: &PjrtClient,
    module_name: impl Into<String>,
    jaxpr: &Jaxpr,
    options: &PjitOptions,
    compile_options: &[u8],
) -> Result<Compiled, CompilerError> {
    let lowered = pjit_lower(module_name, jaxpr, options)?;
    lowered.compile(client, compile_options)
}

/// Lower and compile a `Jaxpr` with front-end topology options on `client`.
pub fn pjit_compile_with_options(
    client: &PjrtClient,
    module_name: impl Into<String>,
    jaxpr: &Jaxpr,
    options: &PjitOptions,
    compile_options: CompileOptions,
) -> Result<Compiled, CompilerError> {
    let lowered = pjit_lower(module_name, jaxpr, options)?;
    lowered.compile_with_options(client, compile_options)
}
