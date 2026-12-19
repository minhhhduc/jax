//! Port of `jax/_src/numpy/ufunc_api.py` (universal function metadata).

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
}
