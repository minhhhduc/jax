//! Port of `jax/_src/numpy/ufunc_api.py` (universal function metadata).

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

    /// Total number of arguments (`nin + nout`).
    pub fn nargs(&self) -> usize {
        self.nin + self.nout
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
}
