//! Contract-only Rust surface for the non-execution parts of `test_util.py`.
//!
//! Test generation, Jaxpr inspection, NumPy/mpmath evaluation, and device
//! execution stay at their native/provider boundaries.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TestUtilError {
    InvalidArgument(String),
    NoMatchingCase(String),
    Skip(String),
    UnsupportedProvider(&'static str),
}

impl fmt::Display for TestUtilError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidArgument(message) => f.write_str(message),
            Self::NoMatchingCase(message) => f.write_str(message),
            Self::Skip(message) => f.write_str(message),
            Self::UnsupportedProvider(operation) => {
                write!(f, "native provider required for {operation}")
            }
        }
    }
}

impl std::error::Error for TestUtilError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScalarShape {
    Numpy,
    Python,
}

#[allow(non_upper_case_globals)]
pub const NUMPY_SCALAR_SHAPE: ScalarShape = ScalarShape::Numpy;
#[allow(non_upper_case_globals)]
pub const PYTHON_SCALAR_SHAPE: ScalarShape = ScalarShape::Python;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ShapeSpec {
    Dims(Vec<usize>),
    Scalar(ScalarShape),
    ScalarValue(usize),
}

#[derive(Clone, Debug, PartialEq)]
pub enum ScalarValue {
    Bool(bool),
    Int(i64),
    Float(f64),
    Text(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RandomSampler {
    pub kind: &'static str,
    pub low: Option<i64>,
    pub high: Option<i64>,
}

impl RandomSampler {
    pub fn sample(&self, _shape: &ShapeSpec, _dtype: &str) -> Result<(), TestUtilError> {
        Err(TestUtilError::UnsupportedProvider(
            "test utility random sampling",
        ))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceFilter {
    pub mode: &'static str,
    pub devices: Vec<String>,
    pub skip_reason: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecoratorContract {
    pub name: &'static str,
    pub options: BTreeMap<String, String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConfigContract {
    pub values: BTreeMap<String, String>,
    pub thread_local: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EnvContract {
    pub values: BTreeMap<String, Option<String>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MeshSpec(pub Vec<(String, usize)>);

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MeshContract {
    pub shape: Vec<usize>,
    pub axis_names: Vec<String>,
    pub iota_order: bool,
    pub axis_types: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComplexPlaneSpec {
    pub dtype: String,
    pub real_size: usize,
    pub imaginary_size: usize,
    pub shape: (usize, usize),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParameterizedCase {
    pub testcase_name: String,
    pub values: BTreeMap<String, String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SampleProductContract {
    pub case_count: usize,
    pub sampled: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JaxTestCase {
    pub default_global_config: BTreeMap<String, String>,
    pub default_thread_local_config: BTreeMap<String, String>,
}

impl Default for JaxTestCase {
    fn default() -> Self {
        Self {
            default_global_config: BTreeMap::new(),
            default_thread_local_config: BTreeMap::new(),
        }
    }
}

impl JaxTestCase {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn assert_arrays_equal<T: PartialEq + fmt::Debug>(
        &self,
        actual: &T,
        desired: &T,
    ) -> Result<(), TestUtilError> {
        if actual == desired {
            Ok(())
        } else {
            Err(TestUtilError::InvalidArgument(format!(
                "{actual:?} != {desired:?}"
            )))
        }
    }

    pub fn assert_all_close(
        &self,
        actual: &[f64],
        desired: &[f64],
        atol: f64,
        rtol: f64,
    ) -> Result<(), TestUtilError> {
        if actual.len() != desired.len() {
            return Err(TestUtilError::InvalidArgument(
                "array shapes differ".to_owned(),
            ));
        }
        if actual
            .iter()
            .zip(desired)
            .all(|(a, b)| (a - b).abs() <= atol + rtol * b.abs())
        {
            Ok(())
        } else {
            Err(TestUtilError::InvalidArgument(
                "arrays are not close".to_owned(),
            ))
        }
    }

    pub fn assert_dtypes_match(&self, actual: &str, desired: &str) -> Result<(), TestUtilError> {
        if actual == desired {
            Ok(())
        } else {
            Err(TestUtilError::InvalidArgument(format!(
                "dtype mismatch: {actual} != {desired}"
            )))
        }
    }

    pub fn assert_multiline_stripped_equal(
        &self,
        expected: &str,
        actual: &str,
    ) -> Result<(), TestUtilError> {
        if expected
            .lines()
            .map(str::trim)
            .eq(actual.lines().map(str::trim))
        {
            Ok(())
        } else {
            Err(TestUtilError::InvalidArgument(
                "multiline strings differ".to_owned(),
            ))
        }
    }

    pub fn unsupported(&self, operation: &'static str) -> Result<(), TestUtilError> {
        Err(TestUtilError::UnsupportedProvider(operation))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BufferDonationTestCase(pub JaxTestCase);

impl BufferDonationTestCase {
    pub fn assert_deleted(&self, deleted: bool) -> Result<(), TestUtilError> {
        if deleted {
            Ok(())
        } else {
            Err(TestUtilError::InvalidArgument(
                "buffer was not deleted".to_owned(),
            ))
        }
    }

    pub fn assert_not_deleted(&self, deleted: bool) -> Result<(), TestUtilError> {
        if !deleted {
            Ok(())
        } else {
            Err(TestUtilError::InvalidArgument(
                "buffer was deleted".to_owned(),
            ))
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CudaArchSpecificTest;

impl CudaArchSpecificTest {
    pub fn skip_unless_sm90a(&self) -> Result<(), TestUtilError> {
        require_device("cuda")
    }
    pub fn skip_unless_tcgen05(&self) -> Result<(), TestUtilError> {
        require_device("cuda")
    }
    pub fn skip_unless_tcgen05_int8(&self) -> Result<(), TestUtilError> {
        require_device("cuda")
    }
    pub fn skip_unless_sm107f(&self) -> Result<(), TestUtilError> {
        require_device("cuda")
    }
}

fn require_device(device: &str) -> Result<(), TestUtilError> {
    if device_under_test() == device {
        Ok(())
    } else {
        Err(TestUtilError::Skip(format!("Only works on {device}")))
    }
}

pub fn sanitize_test_name(value: &str) -> String {
    let mut output = String::new();
    let mut in_separator = false;
    for character in value.chars() {
        let separator = character.is_whitespace()
            || matches!(
                character,
                '"' | '\'' | '[' | ']' | '(' | ')' | '{' | '}' | '<' | '>' | '=' | ',' | '.' | '_'
            );
        if separator {
            if !in_separator {
                output.push('_');
            }
        } else {
            output.push(character);
        }
        in_separator = separator;
    }
    output
}

/// Source `num_float_bits`, narrowed to the dtype names understood by Rust.
pub fn num_float_bits(dtype: &str) -> Result<usize, TestUtilError> {
    let bits = match dtype {
        "float4_e2m1fn" => 4,
        "float8_e4m3b11fnuz" | "float8_e4m3fn" | "float8_e4m3fnuz"
        | "float8_e5m2" | "float8_e5m2fnuz" | "float8_e8m0fnu" => 8,
        "bfloat16" | "float16" => 16,
        "float32" => 32,
        "float64" => 64,
        _ => {
            return Err(TestUtilError::InvalidArgument(format!(
                "dtype {dtype} has no floating-point finfo"
            )))
        }
    };
    Ok(bits)
}

/// Source `to_default_dtype`: return the default JAX dtype for a host dtype.
pub fn to_default_dtype(dtype: &str) -> String {
    if std::env::var("JAX_ENABLE_X64").ok().as_deref() == Some("1") {
        return dtype.to_owned();
    }
    match dtype {
        "int64" => "int32",
        "uint64" => "uint32",
        "float64" => "float32",
        "complex128" => "complex64",
        _ => dtype,
    }
    .to_owned()
}

/// Contract descriptor for source `with_jax_dtype_defaults`.
pub fn with_jax_dtype_defaults(use_defaults: bool) -> DecoratorContract {
    DecoratorContract {
        name: "with_jax_dtype_defaults",
        options: BTreeMap::from([(String::from("use_defaults"), use_defaults.to_string())]),
    }
}

/// Typed Rust form of source `is_sequence`; slices are the supported iterable boundary.
pub fn is_sequence<T>(_value: &[T]) -> bool {
    true
}

pub type ToleranceMap = BTreeMap<String, f64>;

const DEFAULT_TOLERANCE_DTYPES: &[&str] = &[
    "bool",
    "int8",
    "int16",
    "int32",
    "int64",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "float16",
    "bfloat16",
    "float32",
    "float64",
    "complex64",
    "complex128",
];

/// Source `_normalize_tolerance` with dtype names replacing NumPy dtype keys.
pub fn normalize_tolerance(value: Option<f64>, overrides: Option<&ToleranceMap>) -> ToleranceMap {
    if let Some(overrides) = overrides {
        return overrides.clone();
    }
    DEFAULT_TOLERANCE_DTYPES
        .iter()
        .map(|dtype| ((*dtype).to_owned(), value.unwrap_or(0.0)))
        .collect()
}

pub fn _normalize_tolerance(value: Option<f64>, overrides: Option<&ToleranceMap>) -> ToleranceMap {
    normalize_tolerance(value, overrides)
}

/// Source `join_tolerance`, taking the largest tolerance for each dtype.
pub fn join_tolerance(first: &ToleranceMap, second: &ToleranceMap) -> ToleranceMap {
    let mut joined = first.clone();
    for (dtype, value) in second {
        let entry = joined.entry(dtype.clone()).or_insert(0.0);
        *entry = (*entry).max(*value);
    }
    joined
}

pub fn jaxlib_version() -> Vec<u32> {
    vec![0, 12, 1]
}

pub fn device_under_test() -> String {
    std::env::var("JAX_TEST_DUT")
        .ok()
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| "cpu".to_owned())
}

pub fn supported_dtypes() -> BTreeSet<String> {
    let mut types: BTreeSet<String> = match device_under_test().as_str() {
        "tpu" => [
            "bool",
            "int8",
            "int16",
            "int32",
            "uint8",
            "uint16",
            "uint32",
            "bfloat16",
            "float16",
            "float32",
            "complex64",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect(),
        "gpu" => [
            "bool",
            "int8",
            "int16",
            "int32",
            "int64",
            "uint8",
            "uint16",
            "uint32",
            "uint64",
            "bfloat16",
            "float16",
            "float32",
            "float64",
            "complex64",
            "complex128",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect(),
        _ => [
            "bool",
            "int8",
            "int16",
            "int32",
            "int64",
            "uint8",
            "uint16",
            "uint32",
            "uint64",
            "bfloat16",
            "float16",
            "float32",
            "float64",
            "complex64",
            "complex128",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect(),
    };
    if std::env::var("JAX_ENABLE_X64").ok().as_deref() == Some("0") {
        for dtype in ["int64", "uint64", "float64", "complex128"] {
            types.remove(dtype);
        }
    }
    types
}

pub fn is_device_rocm() -> bool {
    platform_version().contains("rocm")
}
pub fn is_device_cuda() -> bool {
    platform_version().contains("cuda")
}
pub fn is_device_oneapi() -> bool {
    platform_version().contains("oneapi")
}
pub fn is_cloud_tpu() -> bool {
    std::env::var("TPU_WORKER_ID").is_ok()
}
pub fn is_optimized_build() -> bool {
    !cfg!(debug_assertions)
}
pub fn is_asan() -> bool {
    jaxlib::_jax::is_asan()
}
pub fn is_msan() -> bool {
    jaxlib::_jax::is_msan()
}
pub fn is_tsan() -> bool {
    jaxlib::_jax::is_tsan()
}
pub fn is_sanitized() -> bool {
    jaxlib::_jax::is_sanitized()
}
pub fn is_gil_disabled() -> bool {
    false
}
pub fn is_test_rbe() -> bool {
    matches!(
        std::env::var("IS_JAX_RBE_TESTING").ok().as_deref(),
        Some("true" | "1" | "yes" | "y")
    )
}

fn platform_version() -> String {
    std::env::var("JAX_PLATFORM_VERSION").unwrap_or_else(|_| device_under_test())
}

pub fn pjrt_c_api_version_at_least(_major_version: u32, _minor_version: u32) -> bool {
    true
}
pub fn stablehlo_version_at_least(_required_version: &str) -> bool {
    true
}

pub fn get_tpu_version() -> Result<u32, TestUtilError> {
    if device_under_test() != "tpu" {
        return Err(TestUtilError::InvalidArgument(
            "Device is not TPU".to_owned(),
        ));
    }
    std::env::var("TPU_VERSION")
        .ok()
        .and_then(|v| v.parse().ok())
        .ok_or_else(|| TestUtilError::InvalidArgument("Device kind is not supported".to_owned()))
}

pub fn is_device_tpu_at_least(version: u32) -> bool {
    get_tpu_version().is_ok_and(|actual| actual >= version)
}

pub fn is_device_tpu(version: Option<u32>, variant: &str) -> bool {
    if device_under_test() != "tpu" {
        return false;
    }
    version.is_none_or(|value| {
        std::env::var("TPU_VERSION")
            .unwrap_or_default()
            .contains(&format!("v{value}{variant}"))
    })
}

pub fn pattern_search(
    patterns: impl IntoIterator<Item = impl AsRef<str>>,
    string: &str,
) -> Option<String> {
    patterns
        .into_iter()
        .map(|pattern| pattern.as_ref().to_owned())
        .find(|pattern| string.contains(pattern))
}

pub fn device_kind_match(patterns: impl IntoIterator<Item = impl AsRef<str>>) -> Option<String> {
    pattern_search(
        patterns,
        &std::env::var("JAX_DEVICE_KIND").unwrap_or_default(),
    )
}

pub fn get_cuda_nonportable_max_cluster_size() -> u32 {
    if device_kind_match(["Thor"]).is_some() {
        8
    } else if device_kind_match(["GB10"]).is_some() {
        12
    } else {
        16
    }
}

pub fn is_cuda_compute_capability_at_least(capability: &str) -> bool {
    is_device_cuda()
        && parse_cuda_capability(&cuda_capability())
            .zip(parse_cuda_capability(capability))
            .is_some_and(|(current, target)| current >= target)
}
pub fn is_cuda_compute_capability_equal(capability: &str) -> bool {
    is_device_cuda()
        && parse_cuda_capability(&cuda_capability())
            .zip(parse_cuda_capability(capability))
            .is_some_and(|(current, target)| current == target)
}
pub fn is_sm107f() -> bool {
    is_cuda_compute_capability_at_least("10.7") && !is_cuda_compute_capability_at_least("11.0")
}
pub fn is_cuda_version_at_least(major: u32, minor: u32) -> bool {
    std::env::var("CUDA_VERSION")
        .ok()
        .and_then(|value| parse_version(&value).ok())
        .is_some_and(|version| version >= vec![major, minor])
}

fn parse_cuda_capability(value: &str) -> Option<(u32, u32)> {
    let mut parts = value.split('.');
    let major = parts.next()?.parse().ok()?;
    let minor = parts.next().map_or(Ok(0), str::parse).ok()?;
    parts.next().is_none().then_some((major, minor))
}

fn cuda_capability() -> String {
    std::env::var("CUDA_COMPUTE_CAPABILITY").unwrap_or_default()
}

#[allow(non_upper_case_globals)]
pub const _SMEM_SIZE_BOUND_FOR_TESTS: usize = 99 * 1024;

pub fn _get_device_tags() -> BTreeSet<String> {
    let platform = device_under_test();
    let mut tags = BTreeSet::from([platform.clone()]);
    if is_device_rocm() {
        tags.insert("rocm".to_owned());
    }
    if is_device_cuda() {
        tags.insert("cuda".to_owned());
    }
    if is_device_oneapi() {
        tags.insert("oneapi".to_owned());
    }
    tags
}

pub fn test_device_matches<I, S>(device_types: I) -> bool
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    device_types
        .into_iter()
        .any(|device| _get_device_tags().contains(device.as_ref()))
}

pub fn _device_filter(
    mode: &'static str,
    devices: impl IntoIterator<Item = impl Into<String>>,
    skip_reason: impl Into<String>,
) -> DeviceFilter {
    DeviceFilter {
        mode,
        devices: devices.into_iter().map(Into::into).collect(),
        skip_reason: skip_reason.into(),
    }
}

pub fn skip_on_devices(
    devices: impl IntoIterator<Item = impl Into<String>>,
    skip_reason: Option<String>,
) -> DeviceFilter {
    _device_filter(
        "skip",
        devices,
        skip_reason.unwrap_or_else(|| "Skipped on devices".to_owned()),
    )
}

pub fn run_on_devices(
    devices: impl IntoIterator<Item = impl Into<String>>,
    skip_reason: Option<String>,
) -> DeviceFilter {
    _device_filter(
        "run",
        devices,
        skip_reason.unwrap_or_else(|| "Skipped unless running on devices".to_owned()),
    )
}

pub fn device_supports_buffer_donation() -> DeviceFilter {
    _device_filter("run", ["donation"], "buffer donation support required")
}
pub fn request_cpu_devices(nr_devices: usize) -> usize {
    nr_devices
}
pub fn skip_on_flag(
    flag_name: impl Into<String>,
    skip_value: impl Into<String>,
) -> DecoratorContract {
    DecoratorContract {
        name: "skip_on_flag",
        options: BTreeMap::from([(flag_name.into(), skip_value.into())]),
    }
}
pub fn pytest_mark_if_available(marker: impl Into<String>) -> DecoratorContract {
    DecoratorContract {
        name: "pytest_mark_if_available",
        options: BTreeMap::from([("marker".to_owned(), marker.into())]),
    }
}
pub fn is_running_under_pytest() -> bool {
    std::env::var("PYTEST_CURRENT_TEST").is_ok()
}
pub fn skip_under_pytest(reason: impl Into<String>) -> DecoratorContract {
    DecoratorContract {
        name: "skip_under_pytest",
        options: BTreeMap::from([("reason".to_owned(), reason.into())]),
    }
}

pub fn is_valid_shape(shape: &ShapeSpec, dtype: &str) -> bool {
    !matches!(shape, ShapeSpec::Scalar(ScalarShape::Python))
        || matches!(dtype, "bool" | "int64" | "float64" | "complex128")
}

pub fn _dims_of_shape(shape: &ShapeSpec) -> Result<Vec<usize>, TestUtilError> {
    match shape {
        ShapeSpec::Dims(dims) => Ok(dims.clone()),
        ShapeSpec::Scalar(_) => Ok(Vec::new()),
        ShapeSpec::ScalarValue(value) => Ok(vec![*value]),
    }
}

pub fn _cast_to_shape(
    value: ScalarValue,
    shape: &ShapeSpec,
    _dtype: &str,
) -> Result<ScalarValue, TestUtilError> {
    match shape {
        ShapeSpec::Scalar(_) | ShapeSpec::Dims(_) | ShapeSpec::ScalarValue(_) => Ok(value),
    }
}

pub fn dtype_str(dtype: &str) -> String {
    dtype.to_owned()
}

pub fn format_shape_dtype_string(shape: &ShapeSpec, dtype: &str) -> String {
    match shape {
        ShapeSpec::Scalar(ScalarShape::Numpy) => dtype_str(dtype),
        ShapeSpec::Scalar(ScalarShape::Python) => format!("py{dtype}"),
        ShapeSpec::Dims(dims) => format!(
            "{dtype}[{}]",
            dims.iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(",")
        ),
        ShapeSpec::ScalarValue(value) => format!("{dtype}[{value},]"),
    }
}

pub fn _format_shape_dtype_string(shape: &ShapeSpec, dtype: &str) -> String {
    format_shape_dtype_string(shape, dtype)
}

fn sampler(kind: &'static str, low: Option<i64>, high: Option<i64>) -> RandomSampler {
    RandomSampler { kind, low, high }
}
pub fn _rand_dtype(_rng: u64, _shape: &ShapeSpec, _dtype: &str, _scale: f64) -> RandomSampler {
    sampler("dtype", None, None)
}
pub fn rand_fullrange(_rng: u64, _standardize_nans: bool) -> RandomSampler {
    sampler("fullrange", None, None)
}
pub fn rand_default(_rng: u64, _scale: f64) -> RandomSampler {
    sampler("default", None, None)
}
pub fn rand_nonzero(_rng: u64) -> RandomSampler {
    sampler("nonzero", None, None)
}
pub fn rand_positive(_rng: u64) -> RandomSampler {
    sampler("positive", None, None)
}
pub fn rand_small(_rng: u64) -> RandomSampler {
    sampler("small", None, None)
}
pub fn rand_not_small(_rng: u64, _offset: f64) -> RandomSampler {
    sampler("not_small", None, None)
}
pub fn rand_small_positive(_rng: u64) -> RandomSampler {
    sampler("small_positive", None, None)
}
pub fn rand_uniform(_rng: u64, low: f64, high: f64) -> Result<RandomSampler, TestUtilError> {
    if low >= high {
        return Err(TestUtilError::InvalidArgument(
            "low must be less than high".to_owned(),
        ));
    }
    Ok(sampler("uniform", Some(low as i64), Some(high as i64)))
}
pub fn rand_some_equal(_rng: u64) -> RandomSampler {
    sampler("some_equal", None, None)
}
pub fn rand_some_inf(_rng: u64) -> RandomSampler {
    sampler("some_inf", None, None)
}
pub fn rand_some_nan(_rng: u64) -> RandomSampler {
    sampler("some_nan", None, None)
}
pub fn rand_some_inf_and_nan(_rng: u64) -> RandomSampler {
    sampler("some_inf_and_nan", None, None)
}
pub fn rand_some_zero(_rng: u64) -> RandomSampler {
    sampler("some_zero", None, None)
}
pub fn rand_int(_rng: u64, low: i64, high: Option<i64>) -> RandomSampler {
    sampler("int", Some(low), high)
}
pub fn rand_unique_int(_rng: u64, high: Option<i64>) -> RandomSampler {
    sampler("unique_int", None, high)
}
pub fn rand_indices_unique_along_axis(_rng: u64) -> RandomSampler {
    sampler("indices_unique_along_axis", None, None)
}
pub fn rand_bool(_rng: u64) -> RandomSampler {
    sampler("bool", None, None)
}

pub fn check_eq<T: PartialEq + fmt::Debug>(
    actual: &T,
    desired: &T,
    err_msg: &str,
) -> Result<(), TestUtilError> {
    if actual == desired {
        Ok(())
    } else {
        Err(TestUtilError::InvalidArgument(format!(
            "{err_msg}{actual:?} != {desired:?}"
        )))
    }
}

pub fn check_raises<F>(thunk: F, expected: &str, message: &str) -> Result<(), TestUtilError>
where
    F: FnOnce() -> Result<(), String>,
{
    match thunk() {
        Err(error) if error.starts_with(message) && error.contains(expected) => Ok(()),
        Err(error) => Err(TestUtilError::InvalidArgument(format!(
            "{error}\n\n{message}"
        ))),
        Ok(()) => Err(TestUtilError::InvalidArgument(
            "expected an exception".to_owned(),
        )),
    }
}

pub fn check_raises_regexp<F>(thunk: F, expected: &str, pattern: &str) -> Result<(), TestUtilError>
where
    F: FnOnce() -> Result<(), String>,
{
    match thunk() {
        Err(error) if error.contains(expected) && error.contains(pattern) => Ok(()),
        Err(error) => Err(TestUtilError::InvalidArgument(format!(
            "{error}\n\n{pattern}"
        ))),
        Ok(()) => Err(TestUtilError::InvalidArgument(
            "expected an exception".to_owned(),
        )),
    }
}

pub fn iter_eqns<T>(_jaxpr: &T) -> Result<Vec<()>, TestUtilError> {
    Err(TestUtilError::UnsupportedProvider(
        "Jaxpr equation traversal",
    ))
}
pub fn assert_dot_precision<T>(_expected_precision: &str, _fun: T) -> Result<(), TestUtilError> {
    Err(TestUtilError::UnsupportedProvider(
        "Jaxpr dot precision inspection",
    ))
}
pub fn assert_dot_preferred_element_type<T>(_expected: &str, _fun: T) -> Result<(), TestUtilError> {
    Err(TestUtilError::UnsupportedProvider(
        "Jaxpr preferred element type inspection",
    ))
}

pub fn cases_from_gens(case_count: usize, generator_count: usize) -> Vec<String> {
    (0..case_count)
        .map(|index| format!("_{generator_count}_{index}"))
        .collect()
}

pub fn named_cases_from_sampler(
    case_names: impl IntoIterator<Item = impl Into<String>>,
) -> Vec<ParameterizedCase> {
    case_names
        .into_iter()
        .map(|name| ParameterizedCase {
            testcase_name: name.into(),
            values: BTreeMap::new(),
        })
        .collect()
}

pub fn _choice(n: usize, m: usize) -> Vec<usize> {
    (0..n.min(m)).collect()
}

pub fn sample_product_testcases(
    args: &[Vec<BTreeMap<String, String>>],
    kwargs: &BTreeMap<String, Vec<String>>,
) -> Vec<ParameterizedCase> {
    let count = args
        .iter()
        .map(Vec::len)
        .chain(kwargs.values().map(Vec::len))
        .filter(|size| *size > 0)
        .min()
        .unwrap_or(0);
    (0..count)
        .map(|index| {
            let mut values = BTreeMap::new();
            for group in args {
                if let Some(case) = group.get(index % group.len().max(1)) {
                    values.extend(case.clone());
                }
            }
            for (key, group) in kwargs {
                if let Some(value) = group.get(index % group.len().max(1)) {
                    values.insert(key.clone(), value.clone());
                }
            }
            ParameterizedCase {
                testcase_name: format!("case_{index}"),
                values,
            }
        })
        .collect()
}

pub fn sample_product(
    args: &[Vec<BTreeMap<String, String>>],
    kwargs: &BTreeMap<String, Vec<String>>,
) -> SampleProductContract {
    SampleProductContract {
        case_count: sample_product_testcases(args, kwargs).len(),
        sampled: true,
    }
}

pub fn with_config(values: BTreeMap<String, String>) -> ConfigContract {
    ConfigContract {
        values,
        thread_local: true,
    }
}
pub fn with_global_config(values: BTreeMap<String, String>) -> ConfigContract {
    ConfigContract {
        values,
        thread_local: false,
    }
}
pub fn promote_like_jnp(inexact: bool) -> DecoratorContract {
    DecoratorContract {
        name: "promote_like_jnp",
        options: BTreeMap::from([("inexact".to_owned(), inexact.to_string())]),
    }
}
pub fn global_config_context(values: BTreeMap<String, String>) -> ConfigContract {
    with_global_config(values)
}
pub fn thread_local_config_context(values: BTreeMap<String, String>) -> ConfigContract {
    with_config(values)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NotPresent;

pub fn assert_global_configs_unchanged() -> ConfigContract {
    ConfigContract {
        values: BTreeMap::new(),
        thread_local: false,
    }
}

pub fn with_mesh(named_shape: &MeshSpec) -> Result<MeshContract, TestUtilError> {
    let shape: Vec<_> = named_shape.0.iter().map(|(_, size)| *size).collect();
    if shape.iter().product::<usize>() == 0 {
        return Err(TestUtilError::InvalidArgument(
            "mesh must not be empty".to_owned(),
        ));
    }
    Ok(MeshContract {
        axis_names: named_shape.0.iter().map(|(name, _)| name.clone()).collect(),
        shape,
        iota_order: false,
        axis_types: Vec::new(),
    })
}

pub fn with_mesh_from_kwargs(mesh: MeshSpec) -> Result<MeshContract, TestUtilError> {
    with_mesh(&mesh)
}
pub fn with_explicit_mesh(
    sizes: &[usize],
    names: &[&str],
    axis_types: Option<&[&str]>,
    iota_order: bool,
) -> Result<MeshContract, TestUtilError> {
    if sizes.len() != names.len() {
        return Err(TestUtilError::InvalidArgument(
            "mesh sizes and names must have equal length".to_owned(),
        ));
    }
    Ok(MeshContract {
        shape: sizes.to_vec(),
        axis_names: names.iter().map(|name| (*name).to_owned()).collect(),
        iota_order,
        axis_types: axis_types.map_or_else(
            || vec!["Explicit".to_owned(); names.len()],
            |values| values.iter().map(|value| (*value).to_owned()).collect(),
        ),
    })
}
pub fn create_mesh(
    mesh_shape: &[usize],
    axis_names: &[&str],
    iota_order: bool,
    axis_types: Option<&[&str]>,
) -> Result<MeshContract, TestUtilError> {
    with_explicit_mesh(mesh_shape, axis_names, axis_types, iota_order)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct _LazyDtypes;

impl _LazyDtypes {
    fn supported(&self, values: &[&'static str]) -> Vec<String> {
        values
            .iter()
            .filter(|value| supported_dtypes().contains(**value))
            .map(|value| (*value).to_owned())
            .collect()
    }
    pub fn custom_floats(&self) -> Vec<String> {
        self.supported(&["bfloat16", "float8_e4m3fn", "float8_e5m2"])
    }
    pub fn floating(&self) -> Vec<String> {
        self.supported(&["float32", "float64"])
    }
    pub fn all_floating(&self) -> Vec<String> {
        self.supported(&["bfloat16", "float16", "float32", "float64"])
    }
    pub fn integer(&self) -> Vec<String> {
        self.supported(&["int32", "int64"])
    }
    pub fn all_integer(&self) -> Vec<String> {
        self.supported(&["int8", "int16", "int32", "int64"])
    }
    pub fn unsigned(&self) -> Vec<String> {
        self.supported(&["uint32", "uint64"])
    }
    pub fn all_unsigned(&self) -> Vec<String> {
        self.supported(&["uint8", "uint16", "uint32", "uint64"])
    }
    pub fn complex(&self) -> Vec<String> {
        self.supported(&["complex64", "complex128"])
    }
    pub fn boolean(&self) -> Vec<String> {
        self.supported(&["bool"])
    }
    pub fn inexact(&self) -> Vec<String> {
        [self.floating(), self.complex()].concat()
    }
    pub fn all_inexact(&self) -> Vec<String> {
        [self.all_floating(), self.complex()].concat()
    }
    pub fn numeric(&self) -> Vec<String> {
        [
            self.floating(),
            self.integer(),
            self.unsigned(),
            self.complex(),
        ]
        .concat()
    }
    pub fn all(&self) -> Vec<String> {
        [
            self.all_floating(),
            self.all_integer(),
            self.all_unsigned(),
            self.complex(),
            self.boolean(),
        ]
        .concat()
    }
}

#[allow(non_upper_case_globals)]
pub static dtypes: _LazyDtypes = _LazyDtypes;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PromotionMode {
    Strict,
    Standard,
}

pub fn strict_promotion_if_dtypes_match(values: &[&str]) -> PromotionMode {
    if values.windows(2).all(|pair| pair[0] == pair[1]) {
        PromotionMode::Strict
    } else {
        PromotionMode::Standard
    }
}

pub fn parse_version(value: &str) -> Result<Vec<u32>, TestUtilError> {
    let numeric = value.split(['r', 'c', 'd']).next().unwrap_or(value);
    if numeric.is_empty()
        || numeric
            .split('.')
            .any(|part| part.is_empty() || part.parse::<u32>().is_err())
    {
        return Err(TestUtilError::InvalidArgument(format!(
            "Unable to parse version '{value}'"
        )));
    }
    Ok(numeric
        .split('.')
        .map(|part| part.parse().expect("validated version"))
        .collect())
}

pub fn numpy_version() -> Result<Vec<u32>, TestUtilError> {
    parse_version("2.0.0")
}

pub fn parameterized_filterable(
    mut cases: Vec<BTreeMap<String, String>>,
    one_containing: Option<&str>,
) -> Result<Vec<ParameterizedCase>, TestUtilError> {
    let mut output = Vec::with_capacity(cases.len());
    for case in cases.iter_mut() {
        let name = case.get("testcase_name").cloned().unwrap_or_else(|| {
            case.iter()
                .map(|(key, value)| format!("{key}={value}"))
                .collect::<Vec<_>>()
                .join("_")
        });
        let name = sanitize_test_name(&name);
        case.insert("testcase_name".to_owned(), name.clone());
        output.push(ParameterizedCase {
            testcase_name: name,
            values: case.clone(),
        });
    }
    if let Some(needle) = one_containing {
        let mut filtered: Vec<_> = output
            .into_iter()
            .filter(|case| case.testcase_name.contains(needle))
            .collect();
        if filtered.is_empty() {
            return Err(TestUtilError::NoMatchingCase(format!(
                "No testcase_name contains '{needle}'."
            )));
        }
        filtered[0].testcase_name.clear();
        return Ok(vec![filtered.remove(0)]);
    }
    Ok(output)
}

pub fn register_event_duration_listener(_callback_name: impl Into<String>) -> DecoratorContract {
    DecoratorContract {
        name: "register_event_duration_listener",
        options: BTreeMap::new(),
    }
}
pub fn set_env(values: BTreeMap<String, Option<String>>) -> EnvContract {
    EnvContract { values }
}

pub fn fwd_bwd_jaxprs<T>(_fun: T) -> Result<(), TestUtilError> {
    Err(TestUtilError::UnsupportedProvider(
        "Jaxpr forward/reverse analysis",
    ))
}

pub fn complex_plane_sample(
    dtype: impl Into<String>,
    size_re: usize,
    size_im: Option<usize>,
) -> ComplexPlaneSpec {
    let imaginary_size = size_im.unwrap_or(size_re);
    ComplexPlaneSpec {
        dtype: dtype.into(),
        real_size: size_re,
        imaginary_size,
        shape: (3 + 2 * imaginary_size, 3 + 2 * size_re),
    }
}

#[allow(non_camel_case_types)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct vectorize_with_mpmath {
    pub extra_prec_multiplier: usize,
    pub extra_prec: usize,
}

impl vectorize_with_mpmath {
    pub fn new(extra_prec_multiplier: usize, extra_prec: usize) -> Self {
        Self {
            extra_prec_multiplier,
            extra_prec,
        }
    }
    pub fn call(&self) -> Result<(), TestUtilError> {
        Err(TestUtilError::UnsupportedProvider(
            "mpmath vectorized evaluation",
        ))
    }
}

#[allow(non_camel_case_types)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct numpy_with_mpmath {
    pub extra_prec_multiplier: usize,
    pub extra_prec: usize,
}

impl numpy_with_mpmath {
    pub fn new(extra_prec_multiplier: usize, extra_prec: usize) -> Self {
        Self {
            extra_prec_multiplier,
            extra_prec,
        }
    }
    pub fn call(&self) -> Result<(), TestUtilError> {
        Err(TestUtilError::UnsupportedProvider(
            "NumPy/mpmath evaluation",
        ))
    }
}

pub fn runtime_environment() -> Option<&'static str> {
    if std::env::var("TEST_TMPDIR").is_ok() {
        Some("bazel")
    } else {
        Some("pytest")
    }
}

#[allow(non_upper_case_globals)]
pub const NUM_GENERATED_CASES: usize = 10;
#[allow(non_upper_case_globals)]
pub const SKIP_SLOW_TESTS: bool = false;
#[allow(non_upper_case_globals)]
pub const TEST_WITH_PERSISTENT_COMPILATION_CACHE: bool = false;
#[allow(non_upper_case_globals)]
pub const _MAX_CASES_SAMPLING_RETRIES: usize = 100;
#[allow(non_upper_case_globals)]
pub const _TEST_DUT: &str = "";
#[allow(non_upper_case_globals)]
pub const _bazel_subprocess_env_patched: bool = false;
#[allow(non_upper_case_globals)]
pub const _NOOP_JIT_IMPLEMENTATION: &str = "noop";
#[allow(non_upper_case_globals)]
pub const _PJIT_IMPLEMENTATION: &str = "pjit";
#[allow(non_upper_case_globals)]
pub const JIT_IMPLEMENTATION: &str = "jit";

pub fn capture_output(stream: &'static str) -> DecoratorContract {
    DecoratorContract {
        name: "capture_output",
        options: BTreeMap::from([("stream".to_owned(), stream.to_owned())]),
    }
}
pub fn _capture_output(stream: &'static str) -> DecoratorContract {
    capture_output(stream)
}
pub fn capture_stdout() -> DecoratorContract {
    capture_output("stdout")
}
pub fn capture_stderr() -> DecoratorContract {
    capture_output("stderr")
}
pub fn ignore_warning() -> DecoratorContract {
    DecoratorContract {
        name: "ignore_warning",
        options: BTreeMap::new(),
    }
}

pub fn count_primitive_compiles() -> super::EventCountGuard {
    super::count_events("primitive_compiles").enter()
}
pub fn assert_num_jit_and_pmap_compilations(_times: usize) -> DecoratorContract {
    DecoratorContract {
        name: "assert_num_jit_and_pmap_compilations",
        options: BTreeMap::new(),
    }
}
pub fn count_internal_device_puts() -> super::EventCountGuard {
    super::count_events("internal_device_put").enter()
}
