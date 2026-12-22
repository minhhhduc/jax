//! Contract metadata from `jax/_src/numpy/array_methods.py`.

use std::collections::BTreeSet;

/// Operator names forwarded to JAX arrays and tracers.
pub const ARRAY_OPERATOR_NAMES: &[&str] = &[
    "getitem", "setitem", "copy", "contains", "deepcopy", "neg", "pos", "abs", "invert",
    "eq", "ne", "lt", "le", "gt", "ge", "add", "radd", "sub", "rsub", "mul", "rmul",
    "truediv", "rtruediv", "floordiv", "rfloordiv", "divmod", "rdivmod", "mod", "rmod",
    "pow", "rpow", "matmul", "rmatmul", "and", "rand", "or", "ror", "xor", "rxor",
    "lshift", "rshift", "rlshift", "rrshift", "round",
];

/// Method names forwarded by `_set_array_base_attributes` and tracers.
pub const ARRAY_METHOD_NAMES: &[&str] = &[
    "__array_namespace__", "all", "any", "argmax", "argmin", "argpartition", "argsort",
    "astype", "byteswap", "choose", "clip", "compress", "conj", "conjugate", "copy",
    "cumprod", "cumsum", "diagonal", "dot", "flatten", "item", "max", "mean", "min",
    "nonzero", "prod", "ptp", "ravel", "repeat", "reshape", "round", "searchsorted",
    "sort", "squeeze", "std", "sum", "swapaxes", "take", "to_device", "trace", "transpose",
    "var", "view", "_split", "_multi_slice",
];

/// Properties installed on arrays and tracer avals.
pub const ARRAY_PROPERTY_NAMES: &[&str] = &[
    "flat", "T", "mT", "real", "imag", "nbytes", "itemsize", "at",
];

/// Methods present only on the concrete implementation.
pub const ARRAY_IMPL_ONLY_METHOD_NAMES: &[&str] = &["_unstack"];

/// The Rust equivalent of Python's dynamic class mutation is an immutable
/// descriptor consumed by the array/native boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArrayMethodRegistration {
    pub operators: &'static [&'static str],
    pub methods: &'static [&'static str],
    pub properties: &'static [&'static str],
    pub implementation_only_methods: &'static [&'static str],
}

pub const ARRAY_METHOD_REGISTRATION: ArrayMethodRegistration = ArrayMethodRegistration {
    operators: ARRAY_OPERATOR_NAMES,
    methods: ARRAY_METHOD_NAMES,
    properties: ARRAY_PROPERTY_NAMES,
    implementation_only_methods: ARRAY_IMPL_ONLY_METHOD_NAMES,
};

impl ArrayMethodRegistration {
    pub fn validate(&self) -> Result<(), &'static str> {
        for group in [self.operators, self.methods, self.properties, self.implementation_only_methods] {
            let mut names = BTreeSet::new();
            if !group.iter().all(|name| names.insert(*name)) {
                return Err("array method registration contains duplicate names");
            }
        }
        if !self.methods.contains(&"__array_namespace__") || !self.methods.contains(&"reshape") {
            return Err("array method registration is incomplete");
        }
        Ok(())
    }
}

/// Return the complete idempotent registration descriptor.
pub fn register_jax_array_methods() -> ArrayMethodRegistration {
    ARRAY_METHOD_REGISTRATION
}
