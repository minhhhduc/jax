//! Rust contract for the generated `jaxlib._jax.jax_jit` declarations.

use std::any::Any;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::{Mutex, OnceLock};

use super::config::Config;
use super::rusttree::{RustTreeDef, RustTreeRegistry, RustTreeResult, RustTreeValue};

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PyArgSignature {
    dtype: String,
    shape: Vec<i64>,
    weak_type: bool,
}

impl PyArgSignature {
    pub fn new(dtype: impl Into<String>, shape: Vec<i64>, weak_type: bool) -> Self {
        Self {
            dtype: dtype.into(),
            shape,
            weak_type,
        }
    }

    pub fn dtype(&self) -> &str {
        &self.dtype
    }
    pub fn shape(&self) -> &[i64] {
        &self.shape
    }
    pub const fn weak_type(&self) -> bool {
        self.weak_type
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PyArgValue {
    Scalar {
        dtype: String,
        weak_type: bool,
    },
    Array {
        dtype: String,
        shape: Vec<i64>,
        weak_type: bool,
    },
    Tree(RustTreeValue),
}

#[allow(non_snake_case)]
pub fn _ArgSignatureOfValue(value: &PyArgValue, weak_type: bool) -> PyArgSignature {
    match value {
        PyArgValue::Scalar {
            dtype,
            weak_type: value_weak,
        } => PyArgSignature::new(dtype.clone(), Vec::new(), weak_type || *value_weak),
        PyArgValue::Array {
            dtype,
            shape,
            weak_type: value_weak,
        } => PyArgSignature::new(dtype.clone(), shape.clone(), weak_type || *value_weak),
        PyArgValue::Tree(_) => PyArgSignature::new("object", Vec::new(), weak_type),
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ArgumentSignature {
    static_args: Vec<String>,
    static_arg_names: Vec<String>,
    dynamic_arg_names: Vec<String>,
    dynamic_arg_treedefs: Vec<RustTreeDef>,
}

impl ArgumentSignature {
    pub fn static_args(&self) -> &[String] {
        &self.static_args
    }
    pub fn static_arg_names(&self) -> &[String] {
        &self.static_arg_names
    }
    pub fn dynamic_arg_names(&self) -> &[String] {
        &self.dynamic_arg_names
    }
    pub fn dynamic_arg_treedefs(&self) -> &[RustTreeDef] {
        &self.dynamic_arg_treedefs
    }
}

impl Hash for ArgumentSignature {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.static_args.hash(state);
        self.static_arg_names.hash(state);
        self.dynamic_arg_names.hash(state);
        self.dynamic_arg_treedefs.hash(state);
    }
}

impl fmt::Display for ArgumentSignature {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "static args (positional + keyword): [{}], static arg keyword names: [{}], dynamic arg signatures (positional + keyword): [{}], dynamic arg shardings: []",
            self.static_args.join(","),
            self.static_arg_names.join(","),
            self.dynamic_arg_treedefs
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join("| "),
        )
    }
}

impl ArgumentSignature {
    pub fn debug_string(&self) -> String {
        self.to_string()
    }
}

static DISABLE_JIT_STATE: OnceLock<Mutex<Option<String>>> = OnceLock::new();
static ENABLE_X64_STATE: OnceLock<Mutex<Option<String>>> = OnceLock::new();
static POST_HOOK_STATE: OnceLock<Mutex<Option<String>>> = OnceLock::new();

fn set_state(slot: &OnceLock<Mutex<Option<String>>>, name: String) {
    *slot.get_or_init(|| Mutex::new(None)).lock().unwrap() = Some(name);
}

pub fn set_disable_jit_state<T>(config: &Config<T>)
where
    T: Any + Clone + Send + Sync + 'static,
{
    set_state(&DISABLE_JIT_STATE, config.name().to_owned());
}

pub fn set_enable_x64_state<T>(config: &Config<T>)
where
    T: Any + Clone + Send + Sync + 'static,
{
    set_state(&ENABLE_X64_STATE, config.name().to_owned());
}

pub fn set_post_hook_state<T>(config: &Config<T>)
where
    T: Any + Clone + Send + Sync + 'static,
{
    set_state(&POST_HOOK_STATE, config.name().to_owned());
}

pub fn state_name_disable_jit() -> Option<String> {
    DISABLE_JIT_STATE
        .get()
        .and_then(|state| state.lock().unwrap().clone())
}

pub fn state_name_enable_x64() -> Option<String> {
    ENABLE_X64_STATE
        .get()
        .and_then(|state| state.lock().unwrap().clone())
}

pub fn state_name_post_hook() -> Option<String> {
    POST_HOOK_STATE
        .get()
        .and_then(|state| state.lock().unwrap().clone())
}

pub fn parse_arguments(
    positional_args: &[RustTreeValue],
    keyword_args: &[RustTreeValue],
    kwnames: &[String],
    static_argnums: &[isize],
    static_argnames: &[String],
    rusttree_registry: &RustTreeRegistry,
) -> RustTreeResult<(ArgumentSignature, Vec<RustTreeValue>)> {
    if keyword_args.len() != kwnames.len() {
        return Err(crate::mlir::NativeBoundaryError::invalid(
            "jaxlib._jax.jax_jit.parse_arguments",
            "keyword_args and kwnames must have the same length",
        ));
    }

    let positional_len = positional_args.len() as isize;
    let is_static_positional = |index: usize| {
        static_argnums.iter().any(|candidate| {
            if *candidate < 0 {
                *candidate + positional_len == index as isize
            } else {
                *candidate == index as isize
            }
        })
    };
    let mut signature = ArgumentSignature {
        static_args: Vec::new(),
        static_arg_names: Vec::new(),
        dynamic_arg_names: Vec::new(),
        dynamic_arg_treedefs: Vec::new(),
    };
    let mut flat_dynamic_args = Vec::new();

    for (index, value) in positional_args.iter().enumerate() {
        if is_static_positional(index) {
            signature.static_args.push(format!("{value:?}"));
        } else {
            let (leaves, treedef) = rusttree_registry.flatten(value, None)?;
            signature.dynamic_arg_treedefs.push(treedef);
            flat_dynamic_args.extend(leaves);
        }
    }

    let mut kwargs = kwnames
        .iter()
        .cloned()
        .zip(keyword_args.iter().cloned())
        .collect::<Vec<_>>();
    kwargs.sort_by(|left, right| left.0.cmp(&right.0));
    for (name, value) in kwargs {
        if static_argnames
            .iter()
            .any(|static_name| static_name == &name)
        {
            signature.static_arg_names.push(name);
            signature.static_args.push(format!("{value:?}"));
        } else {
            signature.dynamic_arg_names.push(name);
            let (leaves, treedef) = rusttree_registry.flatten(&value, None)?;
            signature.dynamic_arg_treedefs.push(treedef);
            flat_dynamic_args.extend(leaves);
        }
    }
    Ok((signature, flat_dynamic_args))
}
