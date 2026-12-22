//! Front-end descriptors for `jax._src.internal_test_util.test_harnesses`.
//!
//! The Python module assembles tests around native primitives. Rust keeps the
//! descriptor, filtering, and naming contracts here; primitive execution and
//! random generation remain provider work.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::{Mutex, OnceLock};

pub type Rng = u64;
pub type DType = String;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RandArg {
    pub shape: Vec<usize>,
    pub dtype: DType,
}

impl RandArg {
    pub fn new(shape: impl Into<Vec<usize>>, dtype: impl Into<String>) -> Self {
        Self {
            shape: shape.into(),
            dtype: dtype.into(),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum HarnessValue {
    Int(i64),
    Unsigned(u64),
    Float(f64),
    Bool(bool),
    Text(String),
    Shape(Vec<usize>),
}

#[derive(Clone, Debug, PartialEq)]
pub struct StaticArg {
    pub value: HarnessValue,
}

impl StaticArg {
    pub fn new(value: HarnessValue) -> Self {
        Self { value }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CustomArg {
    pub factory_name: String,
}

impl CustomArg {
    pub fn new(factory_name: impl Into<String>) -> Self {
        Self {
            factory_name: factory_name.into(),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum ArgDescriptor {
    Rand(RandArg),
    Static(StaticArg),
    Custom(CustomArg),
    Value(HarnessValue),
}

impl From<RandArg> for ArgDescriptor {
    fn from(value: RandArg) -> Self {
        Self::Rand(value)
    }
}

impl From<StaticArg> for ArgDescriptor {
    fn from(value: StaticArg) -> Self {
        Self::Static(value)
    }
}

impl From<CustomArg> for ArgDescriptor {
    fn from(value: CustomArg) -> Self {
        Self::Custom(value)
    }
}

impl From<HarnessValue> for ArgDescriptor {
    fn from(value: HarnessValue) -> Self {
        Self::Value(value)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HarnessError {
    InvalidDynamicArgumentCount { expected: usize, actual: usize },
    NoMatchingHarness {
        needle: String,
        names: Vec<String>,
    },
    UnsupportedProvider { operation: &'static str },
}

impl fmt::Display for HarnessError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDynamicArgumentCount { expected, actual } => {
                write!(f, "expected {expected} dynamic arguments, got {actual}")
            }
            Self::NoMatchingHarness { needle, names } => {
                write!(f, "Cannot find test case with name containing {needle}.Names are:")?;
                for name in names {
                    write!(f, "{name}")?;
                }
                Ok(())
            }
            Self::UnsupportedProvider { operation } => {
                write!(f, "native provider required for {operation}")
            }
        }
    }
}

impl std::error::Error for HarnessError {}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Limitation {
    pub description: String,
    pub enabled: bool,
    pub devices: Vec<String>,
    pub dtypes: Vec<String>,
    pub skip_run: bool,
}

impl Limitation {
    pub fn new(
        description: impl Into<String>,
        enabled: bool,
        devices: impl IntoIterator<Item = impl Into<String>>,
        dtypes: impl IntoIterator<Item = impl Into<String>>,
        skip_run: bool,
    ) -> Self {
        Self {
            description: description.into(),
            enabled,
            devices: devices.into_iter().map(Into::into).collect(),
            dtypes: dtypes.into_iter().map(Into::into).collect(),
            skip_run,
        }
    }

    pub fn all(description: impl Into<String>) -> Self {
        Self::new(
            description,
            true,
            ["cpu", "gpu", "tpu"],
            std::iter::empty::<&str>(),
            false,
        )
    }

    pub fn filter(&self, device: Option<&str>, dtype: Option<&str>) -> bool {
        self.enabled
            && (self.dtypes.is_empty()
                || dtype.is_none_or(|value| self.dtypes.iter().any(|d| d == value)))
            && device.is_none_or(|value| self.devices.iter().any(|d| d == value))
    }
}

impl fmt::Display for Limitation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "\"{}\" devices={:?} dtypes={:?}",
            self.description, self.devices, self.dtypes
        )?;
        if self.skip_run {
            write!(f, " (skip_run) ")
        } else {
            Ok(())
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Harness {
    pub group_name: String,
    pub name: String,
    pub fullname: String,
    pub callable_name: String,
    pub arg_descriptors: Vec<ArgDescriptor>,
    pub dtype: DType,
    pub jax_unimplemented: Vec<Limitation>,
    pub rng_factory: String,
    pub params: BTreeMap<String, String>,
}

/// Source `define`'s frontend payload. Callable execution and RNG creation
/// remain provider work, but their names, argument order, and metadata are
/// retained for native-boundary consumers.
#[derive(Clone, Debug, PartialEq)]
pub struct HarnessContract {
    pub factory_name: String,
    pub group_name: Option<String>,
    pub name: String,
    pub callable_name: String,
    pub arg_descriptors: Vec<ArgDescriptor>,
    pub dtype: DType,
    pub rng_factory: String,
    pub jax_unimplemented: Vec<Limitation>,
    pub params: BTreeMap<String, String>,
}

impl HarnessContract {
    pub fn new(
        factory_name: impl Into<String>,
        group_name: Option<impl Into<String>>,
        name: impl Into<String>,
        callable_name: impl Into<String>,
        arg_descriptors: impl Into<Vec<ArgDescriptor>>,
        dtype: impl Into<String>,
    ) -> Self {
        let factory_name = factory_name.into();
        let mut params = BTreeMap::new();
        params.insert("factory".to_owned(), factory_name.clone());
        Self {
            factory_name,
            group_name: group_name.map(Into::into),
            name: name.into(),
            callable_name: callable_name.into(),
            arg_descriptors: arg_descriptors.into(),
            dtype: dtype.into(),
            rng_factory: "rand_default".to_owned(),
            jax_unimplemented: Vec::new(),
            params,
        }
    }

    pub fn with_rng_factory(mut self, name: impl Into<String>) -> Self {
        self.rng_factory = name.into();
        self
    }

    pub fn with_limitation(mut self, limitation: Limitation) -> Self {
        self.jax_unimplemented.push(limitation);
        self
    }

    pub fn with_param(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.params.insert(key.into(), value.into());
        self
    }

    pub fn build(self) -> Harness {
        let group_name = self.group_name.unwrap_or_default();
        let mut harness = if group_name.is_empty() {
            Harness::new_without_group(
                self.name,
                self.callable_name,
                self.arg_descriptors,
                self.dtype,
            )
        } else {
            Harness::new(
                group_name,
                self.name,
                self.callable_name,
                self.arg_descriptors,
                self.dtype,
            )
        };
        harness.rng_factory = self.rng_factory;
        harness.jax_unimplemented = self.jax_unimplemented;
        harness.params = self.params;
        harness
    }
}

impl Harness {
    pub fn new(
        group_name: impl Into<String>,
        name: impl Into<String>,
        callable_name: impl Into<String>,
        arg_descriptors: impl Into<Vec<ArgDescriptor>>,
        dtype: impl Into<String>,
    ) -> Self {
        let group_name = sanitize_test_name(group_name.into());
        let name = sanitize_test_name(name.into());
        let fullname = format!("{group_name}_{name}");
        Self {
            group_name,
            name,
            fullname,
            callable_name: callable_name.into(),
            arg_descriptors: arg_descriptors.into(),
            dtype: dtype.into(),
            jax_unimplemented: Vec::new(),
            rng_factory: "rand_default".to_owned(),
            params: BTreeMap::new(),
        }
    }

    /// Source `Harness` variant with no primitive group prefix.
    pub fn new_without_group(
        name: impl Into<String>,
        callable_name: impl Into<String>,
        arg_descriptors: impl Into<Vec<ArgDescriptor>>,
        dtype: impl Into<String>,
    ) -> Self {
        let name = sanitize_test_name(name.into());
        Self {
            group_name: String::new(),
            fullname: name.clone(),
            name,
            callable_name: callable_name.into(),
            arg_descriptors: arg_descriptors.into(),
            dtype: dtype.into(),
            jax_unimplemented: Vec::new(),
            rng_factory: "rand_default".to_owned(),
            params: BTreeMap::new(),
        }
    }

    pub fn with_limitation(mut self, limitation: Limitation) -> Self {
        self.jax_unimplemented.push(limitation);
        self
    }

    pub fn with_param(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.params.insert(key.into(), value.into());
        self
    }

    pub fn with_rng_factory(mut self, name: impl Into<String>) -> Self {
        self.rng_factory = name.into();
        self
    }

    /// Returns static values. Random/custom descriptors stay at the native boundary.
    pub fn args_maker(&self, _rng: Rng) -> Result<Vec<HarnessValue>, HarnessError> {
        self.arg_descriptors
            .iter()
            .map(resolve_descriptor)
            .collect()
    }

    pub fn dyn_args_maker(&self, rng: Rng) -> Result<Vec<HarnessValue>, HarnessError> {
        self.arg_descriptors
            .iter()
            .filter(|descriptor| !matches!(descriptor, ArgDescriptor::Static(_)))
            .map(|descriptor| resolve_descriptor_with_rng(descriptor, rng))
            .collect()
    }

    pub fn args_from_dynargs(
        &self,
        dyn_args: &[HarnessValue],
    ) -> Result<Vec<HarnessValue>, HarnessError> {
        let expected = self
            .arg_descriptors
            .iter()
            .filter(|d| !matches!(d, ArgDescriptor::Static(_)))
            .count();
        if expected != dyn_args.len() {
            return Err(HarnessError::InvalidDynamicArgumentCount {
                expected,
                actual: dyn_args.len(),
            });
        }
        let mut next = 0;
        let mut all = Vec::with_capacity(self.arg_descriptors.len());
        for descriptor in &self.arg_descriptors {
            match descriptor {
                ArgDescriptor::Static(value) => all.push(value.value.clone()),
                _ => {
                    all.push(dyn_args[next].clone());
                    next += 1;
                }
            }
        }
        Ok(all)
    }

    /// Builds the argument contract; invoking the Python callable is provider work.
    pub fn dyn_fun(&self, dyn_args: &[HarnessValue]) -> Result<Vec<HarnessValue>, HarnessError> {
        let _ = self.args_from_dynargs(dyn_args)?;
        Err(HarnessError::UnsupportedProvider {
            operation: "test harness callable execution",
        })
    }

    pub fn filter(
        &self,
        device_under_test: &str,
        include_jax_unimpl: bool,
        one_containing: Option<&str>,
    ) -> bool {
        if !include_jax_unimpl
            && self
                .jax_unimplemented
                .iter()
                .any(|limitation| limitation.filter(Some(device_under_test), Some(&self.dtype)))
        {
            return false;
        }
        one_containing.is_none_or(|needle| self.fullname.contains(needle))
    }
}

impl fmt::Display for Harness {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.fullname.fmt(f)
    }
}

fn resolve_descriptor(descriptor: &ArgDescriptor) -> Result<HarnessValue, HarnessError> {
    resolve_descriptor_with_rng(descriptor, 0)
}

fn resolve_descriptor_with_rng(
    descriptor: &ArgDescriptor,
    _rng: Rng,
) -> Result<HarnessValue, HarnessError> {
    match descriptor {
        ArgDescriptor::Static(value) => Ok(value.value.clone()),
        ArgDescriptor::Value(value) => Ok(value.clone()),
        ArgDescriptor::Rand(_) | ArgDescriptor::Custom(_) => {
            Err(HarnessError::UnsupportedProvider {
                operation: "test harness random argument generation",
            })
        }
    }
}

fn sanitize_test_name(value: String) -> String {
    value
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() || character == '_' {
                character
            } else {
                '_'
            }
        })
        .collect()
}

static ALL_HARNESSES: OnceLock<Mutex<Vec<Harness>>> = OnceLock::new();

fn registry() -> &'static Mutex<Vec<Harness>> {
    ALL_HARNESSES.get_or_init(|| Mutex::new(Vec::new()))
}

pub fn all_harnesses() -> Vec<Harness> {
    registry()
        .lock()
        .expect("harness registry poisoned")
        .clone()
}

pub fn clear_all_harnesses() {
    registry()
        .lock()
        .expect("harness registry poisoned")
        .clear();
}

pub fn define(
    group_name: impl Into<String>,
    name: impl Into<String>,
    callable_name: impl Into<String>,
    arg_descriptors: impl Into<Vec<ArgDescriptor>>,
    dtype: impl Into<String>,
) -> Harness {
    let harness = Harness::new(group_name, name, callable_name, arg_descriptors, dtype);
    registry()
        .lock()
        .expect("harness registry poisoned")
        .push(harness.clone());
    harness
}

pub fn define_contract(contract: HarnessContract) -> Harness {
    let harness = contract.build();
    registry()
        .lock()
        .expect("harness registry poisoned")
        .push(harness.clone());
    harness
}

#[derive(Clone, Debug, PartialEq)]
pub struct ParameterizedCase {
    pub testcase_name: String,
    pub harness: Harness,
}

pub fn parameterized(
    harnesses: impl IntoIterator<Item = Harness>,
    device: &str,
    one_containing: Option<&str>,
    include_jax_unimpl: bool,
) -> Result<Vec<ParameterizedCase>, HarnessError> {
    let needle = one_containing
        .map(str::to_owned)
        .or_else(|| std::env::var("JAX_TEST_HARNESS_ONE_CONTAINING").ok());
    let harnesses: Vec<_> = harnesses.into_iter().collect();
    let cases: Vec<_> = harnesses
        .iter()
        .filter(|harness| harness.filter(device, include_jax_unimpl, needle.as_deref()))
        .map(|harness| ParameterizedCase {
            testcase_name: needle
                .as_ref()
                .map_or_else(|| harness.fullname.clone(), |_| String::new()),
            harness: harness.clone(),
        })
        .collect();
    if needle.is_some() && cases.is_empty() {
        return Err(HarnessError::NoMatchingHarness {
            needle: needle.unwrap(),
            names: harnesses.iter().map(|harness| harness.fullname.clone()).collect(),
        });
    }
    Ok(cases)
}

pub fn dtypes_to_str(dtype_list: &[&str], empty_means_all: bool) -> String {
    if dtype_list.is_empty() && empty_means_all {
        return "all".to_owned();
    }
    let mut names: BTreeSet<String> = dtype_list.iter().map(|dtype| (*dtype).to_owned()).collect();
    collapse(&mut names, &["int8", "int16", "int32", "int64"], "signed");
    collapse(
        &mut names,
        &["uint8", "uint16", "uint32", "uint64"],
        "unsigned",
    );
    collapse(&mut names, &["signed", "unsigned"], "integer");
    collapse(
        &mut names,
        &["bfloat16", "float16", "float32", "float64"],
        "floating",
    );
    collapse(&mut names, &["complex64", "complex128"], "complex");
    collapse(&mut names, &["floating", "complex"], "inexact");
    collapse(&mut names, &["integer", "inexact", "bool"], "all");
    names.into_iter().collect::<Vec<_>>().join(", ")
}

fn collapse(names: &mut BTreeSet<String>, members: &[&str], replacement: &str) {
    if members.iter().all(|member| names.contains(*member)) {
        for member in members {
            names.remove(*member);
        }
        names.insert(replacement.to_owned());
    }
}

fn bitcast_class(dtype: &str) -> Option<String> {
    let bits = match dtype {
        "bool" => return Some("bool".to_owned()),
        "int8" | "uint8" | "float8_e4m3fn" | "float8_e4m3fnuz" => 8,
        "int16" | "uint16" | "float16" | "bfloat16" => 16,
        "int32" | "uint32" | "float32" => 32,
        "int64" | "uint64" | "float64" => 64,
        "complex64" | "complex128" => return Some(dtype.to_owned()),
        _ => return None,
    };
    Some(bits.to_string())
}

pub fn _can_bitcast(dtype: &str, target_dtype: &str) -> bool {
    match (bitcast_class(dtype), bitcast_class(target_dtype)) {
        (Some(left), Some(right)) if left == dtype || right == target_dtype => left == right,
        (Some(left), Some(right)) => left == right,
        _ => false,
    }
}

pub fn _get_max_identity(dtype: &str) -> Option<HarnessValue> {
    Some(match dtype {
        "float16" | "float32" | "float64" | "bfloat16" => HarnessValue::Float(f64::NEG_INFINITY),
        "int8" | "int16" | "int32" | "int64" => HarnessValue::Int(i64::MIN),
        "uint8" | "uint16" | "uint32" | "uint64" => HarnessValue::Unsigned(0),
        "bool" => HarnessValue::Bool(false),
        _ => return None,
    })
}

pub fn _get_min_identity(dtype: &str) -> Option<HarnessValue> {
    Some(match dtype {
        "float16" | "float32" | "float64" | "bfloat16" => HarnessValue::Float(f64::INFINITY),
        "int8" | "int16" | "int32" | "int64" => HarnessValue::Int(i64::MAX),
        "uint8" | "uint16" | "uint32" | "uint64" => HarnessValue::Unsigned(u64::MAX),
        "bool" => HarnessValue::Bool(true),
        _ => return None,
    })
}

pub fn requires_xla_for_reduce(name: &str, dtype: &str) -> bool {
    if !matches!(name, "min" | "max" | "add") {
        return true;
    }
    if matches!(name, "min" | "max")
        && matches!(
            dtype,
            "bool" | "uint32" | "uint64" | "complex64" | "complex128"
        )
    {
        return true;
    }
    if name == "min" && matches!(dtype, "uint8" | "uint16") {
        return true;
    }
    name == "add" && !matches!(dtype, "bfloat16" | "float16" | "float32" | "float64")
}

pub fn wrap_and_split() -> Result<Vec<u32>, HarnessError> {
    Err(HarnessError::UnsupportedProvider {
        operation: "jax.random key generation",
    })
}

fn placeholder_factory(helper: &'static str, name: impl Into<String>) -> Harness {
    define_contract(HarnessContract::new(
        helper,
        Some(helper),
        name,
        helper,
        Vec::<ArgDescriptor>::new(),
        "opaque",
    ))
}

macro_rules! harness_factory {
    ($($name:ident),+ $(,)?) => { $(
        pub fn $name(name: impl Into<String>) -> Harness { placeholder_factory(stringify!($name), name) }
    )+ };
}

harness_factory!(
    _make_unary_elementwise_harness,
    _make_round_harness,
    _make_convert_element_type_harness,
    _make_integer_pow_harness,
    _make_pow_harness,
    _make_reshape_harness,
    _make_rev_harness,
    _make_device_put_harness,
    _make_bitcast_convert_type_harness,
    _make_add_any_harness,
    _make_comparator_harness,
    _make_argminmax_harness,
    _make_iota_harness,
    _make_div_rem_harness,
    _make_binary_elementwise_harnesses,
    _make_broadcast_in_dim_harness,
    _make_scatter_harness,
    _make_select_n_harness,
    _make_transpose_harness,
    _make_cumreduce_harness,
    _make_top_k_harness,
    _make_sort_harness,
    _make_cholesky_arg,
    _make_fft_harness,
    _make_triangular_eigh_operand,
    _make_triangular_solve_harness,
    _make_linear_solve_harnesses,
    _make_slice_harness,
    _make_complex_harness,
    _make_conj_harness,
    _make_real_imag_harness,
    _make_dynamic_slice_harness,
    _make_dynamic_update_slice_harness,
    _make_squeeze_harness,
    _make_select_and_scatter_add_harness,
    _make_select_and_gather_add_harness,
    _make_reduce_harness,
    _make_reduce_window_harness,
    _make_reducer_harness,
    _make_clamp_harness,
    _make_dot_general_harness,
    _make_concatenate_harness,
    _make_conv_harness,
    _make_iota_2x32_shape_harness,
);

pub const _LAX_COMPARATORS: &[(&str, &str)] = &[
    ("eq", "equal"),
    ("ne", "not_equal"),
    ("ge", "greater_equal"),
    ("gt", "greater"),
    ("le", "less_equal"),
    ("lt", "less"),
];

pub const PREFERRED_TYPE_COMBINATIONS: &[(&str, &str)] = &[
    ("float16", "float16"),
    ("float16", "float32"),
    ("float32", "float32"),
    ("float64", "float64"),
    ("int8", "int8"),
    ("int32", "int64"),
    ("complex64", "complex128"),
];

pub const HARNESS_FACTORY_NAMES: &[&str] = &[
    "_make_unary_elementwise_harness",
    "_make_round_harness",
    "_make_convert_element_type_harness",
    "_make_integer_pow_harness",
    "_make_pow_harness",
    "_make_reshape_harness",
    "_make_rev_harness",
    "_make_device_put_harness",
    "_make_bitcast_convert_type_harness",
    "_make_add_any_harness",
    "_make_comparator_harness",
    "_make_argminmax_harness",
    "_make_iota_harness",
    "_make_div_rem_harness",
    "_make_binary_elementwise_harnesses",
    "_make_broadcast_in_dim_harness",
    "_make_scatter_harness",
    "_make_select_n_harness",
    "_make_transpose_harness",
    "_make_cumreduce_harness",
    "_make_top_k_harness",
    "_make_sort_harness",
    "_make_cholesky_arg",
    "_make_fft_harness",
    "_make_triangular_eigh_operand",
    "_make_triangular_solve_harness",
    "_make_linear_solve_harnesses",
    "_make_slice_harness",
    "_make_complex_harness",
    "_make_conj_harness",
    "_make_real_imag_harness",
    "_make_dynamic_slice_harness",
    "_make_dynamic_update_slice_harness",
    "_make_squeeze_harness",
    "_make_select_and_scatter_add_harness",
    "_make_select_and_gather_add_harness",
    "_make_reduce_harness",
    "_make_reduce_window_harness",
    "_make_reducer_harness",
    "_make_clamp_harness",
    "_make_dot_general_harness",
    "_make_concatenate_harness",
    "_make_conv_harness",
    "_make_iota_2x32_shape_harness",
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_names_and_dtype_grouping_are_stable() {
        assert_eq!(
            dtypes_to_str(&["int8", "int16", "int32", "int64"], false),
            "signed"
        );
        assert_eq!(dtypes_to_str(&[], true), "all");
        assert!(_can_bitcast("int32", "float32"));
        assert!(!_can_bitcast("int32", "float64"));
        assert_eq!(_get_max_identity("bool"), Some(HarnessValue::Bool(false)));
        assert!(requires_xla_for_reduce("mul", "float32"));
        assert!(!requires_xla_for_reduce("add", "float32"));
    }

    #[test]
    fn descriptors_filter_and_preserve_static_argument_order() {
        let harness = Harness::new(
            "lax.eq",
            "shape=(2, 3)",
            "lax.eq_p",
            vec![
                RandArg::new([2, 3], "float32").into(),
                StaticArg::new(HarnessValue::Int(1)).into(),
                CustomArg::new("rand_small").into(),
            ],
            "float32",
        )
        .with_limitation(Limitation::new(
            "gpu only",
            true,
            ["gpu"],
            std::iter::empty::<&str>(),
            false,
        ));
        assert_eq!(harness.fullname, "lax_eq_shape__2__3_");
        assert!(!harness.filter("gpu", false, None));
        assert!(harness.filter("cpu", false, None));
        assert_eq!(
            harness
                .args_from_dynargs(&[HarnessValue::Bool(true), HarnessValue::Bool(false)])
                .unwrap()[1],
            HarnessValue::Int(1)
        );
        assert!(matches!(
            harness.args_maker(0),
            Err(HarnessError::UnsupportedProvider { .. })
        ));
    }

    #[test]
    fn parameterization_and_factory_catalog_keep_provider_boundary_explicit() {
        let harness = _make_conv_harness("dtype");
        assert!(HARNESS_FACTORY_NAMES.contains(&"_make_conv_harness"));
        let cases = parameterized([harness], "cpu", None, false).unwrap();
        assert_eq!(cases.len(), 1);
        assert!(wrap_and_split().is_err());
    }
}
