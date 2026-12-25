//! Port of `jax/_src/numpy/ufunc_api.py` (universal function metadata).

use std::fmt;

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

/// Exact upstream `_AT_INPLACE_WARNING`.
pub const AT_INPLACE_WARNING: &str = "Because JAX arrays are immutable, jnp.ufunc.at() cannot operate inplace like\n\
np.ufunc.at(). Instead, you can pass inplace=False and capture the result; e.g.\n\
>>> arr = jnp.add.at(arr, ind, val, inplace=False)\n";

/// Metadata descriptor for a JAX NumPy ufunc (`jax.numpy.ufunc`).
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct UfuncInfo {
    pub name: String,
    pub nin: usize,
    pub nout: usize,
    pub identity: Option<String>,
}

impl UfuncInfo {
    /// Construct a new [`UfuncInfo`].
    pub fn new(name: impl Into<String>, nin: usize, nout: usize, identity: Option<&str>) -> Self {
        Self {
            name: name.into(),
            nin,
            nout,
            identity: identity.map(str::to_owned),
        }
    }

    /// Number of input arguments (`nargs or nin` in upstream `ufunc`).
    pub fn nargs(&self) -> usize {
        self.nin
    }

    pub fn is_unary(&self) -> bool {
        self.nin == 1 && self.nout == 1
    }

    pub fn is_binary(&self) -> bool {
        self.nin == 2 && self.nout == 1
    }

    /// Returns [`AT_INPLACE_WARNING`] when `inplace` is requested.
    pub fn at_inplace_warning(inplace: bool) -> Option<&'static str> {
        if inplace { Some(AT_INPLACE_WARNING) } else { None }
    }

    /// Rejects unsupported `out`/`where` arguments matching `ufunc.__call__`.
    pub fn check_call_unsupported_args(
        &self,
        has_out: bool,
        has_where: bool,
    ) -> Result<(), CoreIrError> {
        if has_out {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::NotImplementedError,
                format!("out argument of {self}"),
            )));
        }
        if has_where {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::NotImplementedError,
                format!("where argument of {self}"),
            )));
        }
        Ok(())
    }
}

impl fmt::Display for UfuncInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<jnp.ufunc '{}'>", self.name)
    }
}
