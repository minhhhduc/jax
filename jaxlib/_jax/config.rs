//! Contract for `jax/jaxlib/_jax/config.pyi` over the native config ABI.

use std::any::Any;
use std::marker::PhantomData;
use std::sync::Arc;

use crate::config::{
    ConfigApiError, ConfigLibrary, ConfigValue, STATUS_INVALID_ARGUMENT, SnapshotKind,
};

/// The source-level unset sentinel. Rust callers use `None` for local clears.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Unset;

#[allow(non_upper_case_globals)]
pub const unset: Unset = Unset;

/// Typed Rust facade over one registered native configuration option.
pub struct Config<T> {
    library: Arc<ConfigLibrary>,
    key: i32,
    name: String,
    _default: ConfigValue,
    _type: PhantomData<T>,
}

impl<T> Config<T>
where
    T: Any + Clone + Send + Sync + 'static,
{
    pub fn new(name: impl Into<String>, value: T) -> Result<Self, ConfigApiError> {
        Self::with_options(name, value, false, false, false)
    }

    pub fn with_options(
        name: impl Into<String>,
        value: T,
        include_in_jit_key: bool,
        include_in_trace_context: bool,
        include_in_jaxpr_eqn_ctx: bool,
    ) -> Result<Self, ConfigApiError> {
        let name = name.into();
        let library = Arc::new(ConfigLibrary::open_bundled()?);
        let default = ConfigValue::new(value);
        let key = library.api().register(
            &name,
            &default,
            include_in_jit_key,
            include_in_trace_context,
            include_in_jaxpr_eqn_ctx,
        )?;
        Ok(Self {
            library,
            key,
            name,
            _default: default,
            _type: PhantomData,
        })
    }

    pub fn value(&self) -> Result<T, ConfigApiError> {
        self.read(self.library.api().get(self.key)?)
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn get_local(&self) -> Result<Option<T>, ConfigApiError> {
        self.library
            .api()
            .get_local(self.key)?
            .map(|value| self.read(value))
            .transpose()
    }

    pub fn get_global(&self) -> Result<T, ConfigApiError> {
        self.read(self.library.api().get_global(self.key)?)
    }

    /// `Some(value)` installs a thread-local value; `None` restores the unset sentinel.
    pub fn set_local(&self, value: Option<T>) -> Result<(), ConfigApiError> {
        let value = value.map(ConfigValue::new);
        self.library.api().set_local(self.key, value.as_ref())
    }

    pub fn swap_local(&self, value: Option<T>) -> Result<Option<T>, ConfigApiError> {
        let value = value.map(ConfigValue::new);
        self.library
            .api()
            .swap_local(self.key, value.as_ref())?
            .map(|previous| self.read(previous))
            .transpose()
    }

    pub fn set_global(&self, value: T) -> Result<(), ConfigApiError> {
        let value = ConfigValue::new(value);
        self.library.api().set_global(self.key, &value)
    }

    fn read(&self, value: ConfigValue) -> Result<T, ConfigApiError> {
        value
            .payload::<T>()
            .cloned()
            .ok_or_else(|| ConfigApiError::Call {
                code: STATUS_INVALID_ARGUMENT,
                message: format!(
                    "configuration value for {} has the wrong Rust type",
                    self.name
                ),
            })
    }
}

pub fn trace_context() -> Result<Vec<ConfigValue>, ConfigApiError> {
    ConfigLibrary::open_bundled()?
        .api()
        .snapshot(SnapshotKind::Trace)
}

pub fn trace_context_names() -> Result<Vec<String>, ConfigApiError> {
    ConfigLibrary::open_bundled()?
        .api()
        .snapshot_names(SnapshotKind::Trace)
}

pub fn jaxpr_eqn_ctx_vals() -> Result<Vec<ConfigValue>, ConfigApiError> {
    ConfigLibrary::open_bundled()?
        .api()
        .snapshot(SnapshotKind::JaxprEqnCtx)
}

pub fn jaxpr_eqn_ctx_names() -> Result<Vec<String>, ConfigApiError> {
    ConfigLibrary::open_bundled()?
        .api()
        .snapshot_names(SnapshotKind::JaxprEqnCtx)
}

pub fn swap_local_jaxpr_eqn_ctx(
    values: &[Option<&ConfigValue>],
) -> Result<Vec<Option<ConfigValue>>, ConfigApiError> {
    ConfigLibrary::open_bundled()?
        .api()
        .swap_local_jaxpr_eqn_ctx(values)
}

pub fn set_local_jaxpr_eqn_ctx(values: &[Option<&ConfigValue>]) -> Result<(), ConfigApiError> {
    ConfigLibrary::open_bundled()?
        .api()
        .set_local_jaxpr_eqn_ctx(values)
}
