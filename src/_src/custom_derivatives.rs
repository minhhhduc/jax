//! Custom JVP and VJP wrapper abstractions
//! (upstream `jax/_src/custom_derivatives.py`).
//!
//! Provides lightweight typed Rust handles that keep a primal callable paired
//! with an optional user-supplied JVP or VJP rule without erasing types or
//! fabricating default derivatives.

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

fn not_implemented(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::NotImplementedError,
        message,
    ))
}

/// Wrapper pairing a primal function `F` with an optional custom JVP rule `J`.
pub struct CustomJvp<F, J = ()> {
    fun: F,
    jvp: Option<J>,
    nondiff_argnums: Vec<usize>,
    symbolic_zeros: bool,
}

impl<F> CustomJvp<F, ()> {
    /// Wrap `fun` as a `custom_jvp` target before registering a JVP rule.
    pub fn new(fun: F) -> Self {
        Self {
            fun,
            jvp: None,
            nondiff_argnums: Vec::new(),
            symbolic_zeros: false,
        }
    }

    /// Specify non-differentiable argument indices.
    pub fn with_nondiff_argnums(mut self, argnums: Vec<usize>) -> Self {
        self.nondiff_argnums = normalize_nondiff_argnums(argnums);
        self
    }

    /// Register a custom JVP rule via [`CustomJvp::defjvp`].
    pub fn defjvp<J>(self, jvp: J) -> CustomJvp<F, J> {
        self.defjvp_with_symbolic_zeros(jvp, false)
    }

    /// Register a custom JVP rule with the source `symbolic_zeros` option.
    pub fn defjvp_with_symbolic_zeros<J>(
        self,
        jvp: J,
        symbolic_zeros: bool,
    ) -> CustomJvp<F, J> {
        CustomJvp {
            fun: self.fun,
            jvp: Some(jvp),
            nondiff_argnums: self.nondiff_argnums,
            symbolic_zeros,
        }
    }
}

pub fn normalize_nondiff_argnums(mut argnums: Vec<usize>) -> Vec<usize> {
    argnums.sort_unstable();
    argnums.dedup();
    argnums
}

pub fn validate_defjvps(nondiff_argnums: &[usize]) -> Result<(), CoreIrError> {
    if nondiff_argnums.is_empty() {
        return Ok(());
    }
    Err(CoreIrError::Source(SourceError::new(
        SourceErrorClass::TypeError,
        "Can't use ``defjvps`` with ``nondiff_argnums``.",
    )))
}

impl<F, J> CustomJvp<F, J> {
    /// Return a reference to the wrapped primal function.
    pub fn fun(&self) -> &F {
        &self.fun
    }

    /// Return non-differentiable argument indices.
    pub fn nondiff_argnums(&self) -> &[usize] {
        &self.nondiff_argnums
    }

    /// Return whether the JVP rule receives symbolic-zero tangents.
    pub fn symbolic_zeros(&self) -> bool {
        self.symbolic_zeros
    }

    /// Return whether a custom JVP rule has been registered.
    pub fn has_jvp(&self) -> bool {
        self.jvp.is_some()
    }

    /// Invoke the wrapped primal function.
    pub fn call<Args, Out>(&self, args: Args) -> Out
    where
        F: Fn(Args) -> Out,
    {
        (self.fun)(args)
    }

    /// Invoke the registered custom JVP rule, or return `NotImplementedError`
    /// if no rule has been defined.
    pub fn call_jvp<Primals, Tangents, Out>(
        &self,
        primals: Primals,
        tangents: Tangents,
    ) -> Result<Out, CoreIrError>
    where
        J: Fn(Primals, Tangents) -> Out,
    {
        let rule = self
            .jvp
            .as_ref()
            .ok_or_else(|| not_implemented("custom_jvp has no JVP rule registered"))?;
        Ok(rule(primals, tangents))
    }
}

/// Construct a [`CustomJvp`] wrapper (source `jax.custom_jvp`).
pub fn custom_jvp<F>(fun: F) -> CustomJvp<F, ()> {
    CustomJvp::new(fun)
}

/// Wrapper pairing a primal function `F` with optional custom forward/backward
/// VJP rules `(Fwd, Bwd)`.
pub struct CustomVjp<F, Fwd = (), Bwd = ()> {
    fun: F,
    fwd: Option<Fwd>,
    bwd: Option<Bwd>,
    nondiff_argnums: Vec<usize>,
    symbolic_zeros: bool,
    optimize_remat: bool,
    generic_batching: bool,
}

impl<F> CustomVjp<F, (), ()> {
    /// Wrap `fun` as a `custom_vjp` target before registering forward/backward rules.
    pub fn new(fun: F) -> Self {
        Self {
            fun,
            fwd: None,
            bwd: None,
            nondiff_argnums: Vec::new(),
            symbolic_zeros: false,
            optimize_remat: false,
            generic_batching: false,
        }
    }

    /// Specify non-differentiable argument indices.
    pub fn with_nondiff_argnums(mut self, argnums: Vec<usize>) -> Self {
        self.nondiff_argnums = normalize_nondiff_argnums(argnums);
        self
    }

    /// Register custom forward and backward VJP rules (source `defvjp`).
    pub fn defvjp<Fwd, Bwd>(self, fwd: Fwd, bwd: Bwd) -> CustomVjp<F, Fwd, Bwd> {
        self.defvjp_with_symbolic_zeros(fwd, bwd, false)
    }

    /// Register custom VJP rules with the source `symbolic_zeros` option.
    pub fn defvjp_with_symbolic_zeros<Fwd, Bwd>(
        self,
        fwd: Fwd,
        bwd: Bwd,
        symbolic_zeros: bool,
    ) -> CustomVjp<F, Fwd, Bwd> {
        self.defvjp_with_options(fwd, bwd, symbolic_zeros, false, false)
            .expect("symbolic zeros without remat optimization is valid")
    }

    pub fn defvjp_with_options<Fwd, Bwd>(
        self,
        fwd: Fwd,
        bwd: Bwd,
        symbolic_zeros: bool,
        optimize_remat: bool,
        generic_batching: bool,
    ) -> Result<CustomVjp<F, Fwd, Bwd>, CoreIrError> {
        if symbolic_zeros && optimize_remat {
            return Err(not_implemented(
                "remat optimization for custom_vjp does not support symbolic zeros",
            ));
        }
        Ok(CustomVjp {
            fun: self.fun,
            fwd: Some(fwd),
            bwd: Some(bwd),
            nondiff_argnums: self.nondiff_argnums,
            symbolic_zeros,
            optimize_remat,
            generic_batching,
        })
    }
}

impl<F, Fwd, Bwd> CustomVjp<F, Fwd, Bwd> {
    /// Return a reference to the wrapped primal function.
    pub fn fun(&self) -> &F {
        &self.fun
    }

    pub(crate) fn fwd(&self) -> Option<&Fwd> {
        self.fwd.as_ref()
    }

    pub(crate) fn bwd(&self) -> Option<&Bwd> {
        self.bwd.as_ref()
    }

    /// Return non-differentiable argument indices.
    pub fn nondiff_argnums(&self) -> &[usize] {
        &self.nondiff_argnums
    }

    /// Return whether the VJP forward rule receives symbolic-zero tangents.
    pub fn symbolic_zeros(&self) -> bool {
        self.symbolic_zeros
    }

    /// Return whether custom VJP rules have been registered.
    pub fn has_vjp(&self) -> bool {
        self.fwd.is_some() && self.bwd.is_some()
    }

    pub fn optimize_remat(&self) -> bool {
        self.optimize_remat
    }

    pub fn generic_batching(&self) -> bool {
        self.generic_batching
    }

    /// Invoke the wrapped primal function.
    pub fn call<Args, Out>(&self, args: Args) -> Out
    where
        F: Fn(Args) -> Out,
    {
        (self.fun)(args)
    }

    /// Invoke the registered forward pass returning `(primal_out, residual)`.
    pub fn call_fwd<Args, Out, Res>(&self, args: Args) -> Result<(Out, Res), CoreIrError>
    where
        Fwd: Fn(Args) -> (Out, Res),
    {
        let fwd = self
            .fwd
            .as_ref()
            .ok_or_else(|| not_implemented("custom_vjp has no forward rule registered"))?;
        Ok(fwd(args))
    }

    /// Invoke the registered backward pass with `(residual, cotangent)`.
    pub fn call_bwd<Res, Cot, Out>(&self, res: Res, cotangent: Cot) -> Result<Out, CoreIrError>
    where
        Bwd: Fn(Res, Cot) -> Out,
    {
        let bwd = self
            .bwd
            .as_ref()
            .ok_or_else(|| not_implemented("custom_vjp has no backward rule registered"))?;
        Ok(bwd(res, cotangent))
    }
}

/// Construct a [`CustomVjp`] wrapper (source `jax.custom_vjp`).
pub fn custom_vjp<F>(fun: F) -> CustomVjp<F, (), ()> {
    CustomVjp::new(fun)
}
