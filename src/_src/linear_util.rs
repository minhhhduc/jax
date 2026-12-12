//! Debug metadata from `jax._src.linear_util`.
//!
//! The transformation and `WrappedFun` portions of the upstream module are
//! intentionally still active.  This file owns the small, immutable metadata
//! value used by those consumers.

use std::fmt;
use std::sync::Arc;

use num_bigint::BigInt;
use unicode_general_category::{GeneralCategory, get_general_category};

use super::core::SourceError;
use super::deprecations;
use super::deprecations::python_repr;

type SourceReprThunk = Arc<dyn Fn() -> Result<String, SourceError> + Send + Sync>;

/// Identity-bearing marker used while a result tree is not available yet.
/// Its source object repr is an explicit provider because Python's default
/// object repr includes a process address that Rust must not fabricate.
#[derive(Clone)]
pub struct InitialResultPaths {
    identity: Arc<()>,
    repr: Option<SourceReprThunk>,
}

impl fmt::Debug for InitialResultPaths {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("InitialResultPaths")
    }
}

impl InitialResultPaths {
    fn singleton() -> Self {
        Self {
            identity: Arc::new(()),
            repr: None,
        }
    }

    /// Returns whether two markers are the same source singleton.
    pub fn is_same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.identity, &other.identity)
    }

    /// Attach the source object's repr supplied by the owning boundary.
    pub fn with_source_repr<F>(&self, repr: F) -> Self
    where
        F: Fn() -> Result<String, SourceError> + Send + Sync + 'static,
    {
        Self {
            identity: self.identity.clone(),
            repr: Some(Arc::new(repr)),
        }
    }

    /// Render the source object's identity repr. The default is the Rust
    /// equivalent's real shared identity address; callers may override it at
    /// an external source boundary when platform formatting must match a
    /// different object-repr convention.
    pub fn try_source_repr(&self) -> Result<String, SourceError> {
        if let Some(repr) = &self.repr {
            return repr();
        }
        Ok(format!(
            "<jax._src.linear_util.InitialResultPaths object at 0x{:x}>",
            Arc::as_ptr(&self.identity) as usize
        ))
    }
}

/// The process-wide initial-result-paths marker.
pub fn initial_result_paths() -> InitialResultPaths {
    static MARKER: std::sync::OnceLock<InitialResultPaths> = std::sync::OnceLock::new();
    MARKER.get_or_init(InitialResultPaths::singleton).clone()
}

/// A source-backed provider for JAX pytree key paths.
///
/// Implementations must perform the actual `tree_util.generate_key_paths`
/// operation.  The provider returns the upstream `keystr(path)` form; this
/// module only applies linear-util's source-defined cleaning operation.
pub trait KeyPathProvider {
    /// Generate key strings in the source pytree leaf order.
    fn generate_key_paths(&self) -> Result<Vec<String>, SourceError>;
}

type ResultPathThunk = Arc<dyn Fn() -> Result<Vec<String>, SourceError> + Send + Sync>;
type ResultPathReprThunk = Arc<dyn Fn() -> Result<String, SourceError> + Send + Sync>;

/// The four source representations accepted by `DebugInfo.result_paths`.
pub enum ResultPaths {
    /// The identity marker used before a thunk is installed.
    Initial(InitialResultPaths),
    /// Resolved paths.
    Known(Arc<[String]>),
    /// A deferred source callback. It is only evaluated by
    /// [`DebugInfo::resolve_result_paths`].
    Callable(ResultPathThunk),
    /// A deferred callback with an explicit source representation provider.
    CallableWithRepr {
        callback: ResultPathThunk,
        repr: ResultPathReprThunk,
    },
    /// Unknown paths (`None` in the source named tuple).
    Unknown,
}

impl Clone for ResultPaths {
    fn clone(&self) -> Self {
        match self {
            Self::Initial(value) => Self::Initial(value.clone()),
            Self::Known(value) => Self::Known(value.clone()),
            Self::Callable(value) => Self::Callable(value.clone()),
            Self::CallableWithRepr { callback, repr } => Self::CallableWithRepr {
                callback: callback.clone(),
                repr: repr.clone(),
            },
            Self::Unknown => Self::Unknown,
        }
    }
}

impl fmt::Debug for ResultPaths {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Initial(_) => formatter.write_str("InitialResultPaths"),
            Self::Known(value) => formatter.debug_tuple("Known").field(value).finish(),
            Self::Callable(_) => formatter.write_str("Callable(<thunk>)"),
            Self::CallableWithRepr { .. } => formatter.write_str("Callable(<thunk>, <repr>)"),
            Self::Unknown => formatter.write_str("Unknown"),
        }
    }
}

impl ResultPaths {
    /// Construct resolved paths while sharing their immutable allocation.
    pub fn known(paths: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Self::Known(paths.into_iter().map(Into::into).collect::<Vec<_>>().into())
    }

    /// Construct the deferred callback representation.
    pub fn callable<F>(callback: F) -> Self
    where
        F: Fn() -> Result<Vec<String>, SourceError> + Send + Sync + 'static,
    {
        Self::Callable(Arc::new(callback))
    }

    /// Construct a deferred callback with an explicit source repr provider.
    pub fn callable_with_repr<F, R>(callback: F, repr: R) -> Self
    where
        F: Fn() -> Result<Vec<String>, SourceError> + Send + Sync + 'static,
        R: Fn() -> Result<String, SourceError> + Send + Sync + 'static,
    {
        Self::CallableWithRepr {
            callback: Arc::new(callback),
            repr: Arc::new(repr),
        }
    }

    /// Construct the source singleton representation.
    pub fn initial() -> Self {
        Self::Initial(initial_result_paths())
    }

    /// Construct the source singleton with an explicit object repr provider.
    pub fn initial_with_repr<F>(repr: F) -> Self
    where
        F: Fn() -> Result<String, SourceError> + Send + Sync + 'static,
    {
        Self::Initial(initial_result_paths().with_source_repr(repr))
    }

    /// Returns resolved paths when this value is known.
    pub fn as_slice(&self) -> Option<&[String]> {
        match self {
            Self::Known(paths) => Some(paths),
            _ => None,
        }
    }
}

/// Immutable metadata about a traced function and its flattened arguments/results.
///
/// ```compile_fail
/// use jax::_src::linear_util::{DebugInfo, ResultPaths};
/// let mut info = DebugInfo::new("jit", "f", None, ResultPaths::Unknown);
/// info.traced_for = "grad".into();
/// ```
#[derive(Clone, Debug)]
pub struct DebugInfo {
    traced_for: Arc<str>,
    func_src_info: Arc<str>,
    arg_names: Option<Arc<[String]>>,
    result_paths: ResultPaths,
}

impl DebugInfo {
    /// Construct the source named-tuple equivalent.
    pub fn new(
        traced_for: impl Into<String>,
        func_src_info: impl Into<String>,
        arg_names: Option<Vec<String>>,
        result_paths: ResultPaths,
    ) -> Self {
        Self {
            traced_for: Arc::from(traced_for.into()),
            func_src_info: Arc::from(func_src_info.into()),
            arg_names: arg_names.map(Into::into),
            result_paths,
        }
    }

    /// Read-only access to the source `traced_for` field.
    pub fn traced_for(&self) -> &Arc<str> {
        &self.traced_for
    }

    /// Read-only access to the source `func_src_info` field.
    pub fn func_src_info(&self) -> &Arc<str> {
        &self.func_src_info
    }

    /// Read-only access to the source `arg_names` field.
    pub fn arg_names(&self) -> Option<&Arc<[String]>> {
        self.arg_names.as_ref()
    }

    /// Read-only access to the source `result_paths` field.
    pub fn result_paths(&self) -> &ResultPaths {
        &self.result_paths
    }

    /// Render the NamedTuple representation used by source assertion
    /// diagnostics rather than Rust's struct-style `Debug` form. A bare
    /// callable result-path thunk has no representable source identity;
    /// callers requiring an assertion diagnostic for it must construct the
    /// value with [`ResultPaths::callable_with_repr`].
    pub fn try_source_repr(&self) -> Result<String, SourceError> {
        Ok(format!(
            "DebugInfo(traced_for={}, func_src_info={}, arg_names={}, result_paths={})",
            python_repr(self.traced_for.as_ref()),
            python_repr(self.func_src_info.as_ref()),
            self.arg_names
                .as_deref()
                .map_or_else(|| "None".to_owned(), source_tuple_repr),
            self.result_paths_source_repr()?,
        ))
    }

    fn result_paths_source_repr(&self) -> Result<String, SourceError> {
        match &self.result_paths {
            ResultPaths::Unknown => Ok("None".to_owned()),
            ResultPaths::Known(values) => Ok(source_tuple_repr(values)),
            ResultPaths::Initial(marker) => marker.try_source_repr(),
            ResultPaths::Callable(_) => Err(SourceError::new(
                super::core::SourceErrorClass::ProviderError,
                "DebugInfo result_paths requires a source representation provider",
            )),
            ResultPaths::CallableWithRepr { repr, .. } => repr(),
        }
    }

    /// Explicit replacement, analogous to `NamedTuple._replace`.
    pub fn replace(&self, replacement: DebugInfoReplacement) -> Self {
        Self {
            traced_for: replacement
                .traced_for
                .map(Arc::from)
                .unwrap_or_else(|| self.traced_for.clone()),
            func_src_info: replacement
                .func_src_info
                .map(Arc::from)
                .unwrap_or_else(|| self.func_src_info.clone()),
            arg_names: replacement
                .arg_names
                .map(|value| value.map(Into::into))
                .unwrap_or_else(|| self.arg_names.clone()),
            result_paths: replacement
                .result_paths
                .unwrap_or_else(|| self.result_paths.clone()),
        }
    }

    /// Return a copy with result paths resolved. The initial marker is an
    /// assertion failure, matching the upstream identity assertion.
    pub fn resolve_result_paths(&self) -> Result<Self, SourceError> {
        match &self.result_paths {
            ResultPaths::Initial(marker) => {
                assert!(
                    !marker.is_same(&initial_result_paths()),
                    "initial result paths were not replaced"
                );
                unreachable!()
            }
            ResultPaths::Callable(callback) => {
                let paths = callback()?;
                Ok(self.replace(DebugInfoReplacement {
                    result_paths: Some(ResultPaths::known(paths)),
                    ..DebugInfoReplacement::default()
                }))
            }
            ResultPaths::CallableWithRepr { callback, .. } => {
                let paths = callback()?;
                Ok(self.replace(DebugInfoReplacement {
                    result_paths: Some(ResultPaths::known(paths)),
                    ..DebugInfoReplacement::default()
                }))
            }
            ResultPaths::Known(_) | ResultPaths::Unknown => Ok(self.clone()),
        }
    }

    /// The first space-delimited component, as in `func_src_info.split(" ")[0]`.
    pub fn func_name(&self) -> &str {
        self.func_src_info.split(' ').next().unwrap_or("")
    }

    /// Replace only the function-name component, preserving source spacing.
    pub fn replace_func_name(&self, name: impl Into<String>) -> Self {
        let mut components: Vec<&str> = self.func_src_info.split(' ').collect();
        if components.is_empty() {
            components.push("");
        }
        let mut source = name.into();
        if components.len() > 1 {
            source.push(' ');
            source.push_str(&components[1..].join(" "));
        }
        self.replace(DebugInfoReplacement {
            func_src_info: Some(source),
            ..DebugInfoReplacement::default()
        })
    }

    /// Delegate result-tree traversal to a source-backed provider.
    pub fn set_result_paths<P: KeyPathProvider>(&self, value: &P) -> Result<Self, SourceError> {
        let paths = value
            .generate_key_paths()?
            .into_iter()
            .map(|path| format!("result{}", clean_keystr_arg_names(&path)))
            .collect::<Vec<_>>();
        Ok(self.replace(DebugInfoReplacement {
            result_paths: Some(ResultPaths::known(paths)),
            ..DebugInfoReplacement::default()
        }))
    }

    /// Return the filename parsed by the exact source regex.
    pub fn func_filename(&self) -> Option<String> {
        parse_func_src_info(&self.func_src_info).map(|(filename, _)| filename)
    }

    /// Return the source line using arbitrary-precision Unicode decimal parsing.
    pub fn func_lineno(&self) -> Option<BigInt> {
        parse_func_src_info(&self.func_src_info).map(|(_, line)| line)
    }

    pub fn safe_arg_names(&self, expected_count: usize) -> Vec<String> {
        self.assert_arg_names(expected_count);
        self.arg_names
            .as_deref()
            .map_or_else(|| vec![String::new(); expected_count], ToOwned::to_owned)
    }

    pub fn assert_arg_names(&self, expected_count: usize) {
        self.try_assert_arg_names(expected_count)
            .unwrap_or_else(|error| panic!("{error}"));
    }

    /// Check the source argument-name invariant without unwinding.  The
    /// constructor uses this form so a malformed debug payload remains a
    /// classified source assertion failure.
    pub fn try_assert_arg_names(&self, expected_count: usize) -> Result<(), SourceError> {
        if self
            .arg_names
            .as_deref()
            .is_none_or(|names| names.len() == expected_count)
        {
            Ok(())
        } else {
            let repr = self.try_source_repr()?;
            Err(SourceError::new(
                super::core::SourceErrorClass::AssertionError,
                format!("({}, {repr})", expected_count),
            ))
        }
    }

    pub fn filter_arg_names(&self, keep: &[bool]) -> Option<Vec<String>> {
        self.arg_names.as_ref().map(|_| {
            self.safe_arg_names(keep.len())
                .into_iter()
                .zip(keep.iter().copied())
                .filter_map(|(value, keep)| keep.then_some(value))
                .collect()
        })
    }

    pub fn safe_result_paths(&self, expected_count: usize) -> Vec<String> {
        let ResultPaths::Known(paths) = &self.result_paths else {
            assert!(
                matches!(self.result_paths, ResultPaths::Unknown),
                "{:?}",
                self
            );
            return vec![String::new(); expected_count];
        };
        self.assert_result_paths(expected_count);
        paths.to_vec()
    }

    pub fn assert_result_paths(&self, expected_count: usize) {
        self.try_assert_result_paths(expected_count)
            .unwrap_or_else(|error| panic!("{error}"));
    }

    /// Check the source result-path invariant without unwinding.
    pub fn try_assert_result_paths(&self, expected_count: usize) -> Result<(), SourceError> {
        match &self.result_paths {
            ResultPaths::Unknown => Ok(()),
            ResultPaths::Known(paths) if paths.len() == expected_count => Ok(()),
            ResultPaths::Known(_) => self.assertion_error(Some(expected_count)),
            ResultPaths::Initial(_)
            | ResultPaths::Callable(_)
            | ResultPaths::CallableWithRepr { .. } => self.assertion_error(None),
        }
    }

    fn assertion_error(&self, expected_count: Option<usize>) -> Result<(), SourceError> {
        let repr = self.try_source_repr()?;
        let message = expected_count.map_or(repr.clone(), |count| format!("({count}, {repr})"));
        Err(SourceError::new(
            super::core::SourceErrorClass::AssertionError,
            message,
        ))
    }

    pub fn filter_result_paths(&self, keep: &[bool]) -> Option<Vec<String>> {
        let ResultPaths::Known(paths) = &self.result_paths else {
            assert!(
                matches!(self.result_paths, ResultPaths::Unknown),
                "{:?}",
                self
            );
            return None;
        };
        Some(
            paths
                .iter()
                .zip(keep.iter().copied())
                .filter_map(|(value, keep)| keep.then_some(value.clone()))
                .collect(),
        )
    }

    pub fn with_unknown_names(&self) -> Self {
        self.replace(DebugInfoReplacement {
            arg_names: Some(None),
            result_paths: Some(ResultPaths::Unknown),
            ..DebugInfoReplacement::default()
        })
    }
}

fn source_tuple_repr(values: &[String]) -> String {
    match values {
        [] => "()".to_owned(),
        [value] => format!("({},)", python_repr(value)),
        values => format!(
            "({})",
            values
                .iter()
                .map(|value| python_repr(value))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// Function-shaped constructor for callers that mirror the source helper
/// style. It intentionally uses a distinct internal macro export name so a
/// future `api_util::debug_info` can occupy the root macro namespace.
pub fn debug_info(
    traced_for: impl Into<String>,
    func_src_info: impl Into<String>,
    arg_names: Option<Vec<String>>,
    result_paths: ResultPaths,
) -> DebugInfo {
    DebugInfo::new(traced_for, func_src_info, arg_names, result_paths)
}

/// Explicit field update for [`DebugInfo::replace`]. `None` means unchanged;
/// `Some(None)` clears an optional field.
#[derive(Default)]
pub struct DebugInfoReplacement {
    pub traced_for: Option<String>,
    pub func_src_info: Option<String>,
    pub arg_names: Option<Option<Vec<String>>>,
    pub result_paths: Option<ResultPaths>,
}

/// The warning-producing missing-debug-info compatibility helper.
#[track_caller]
pub fn missing_debug_info(for_what: &str) -> Result<DebugInfo, deprecations::DeprecationError> {
    let message = format!(
        "{for_what} is missing a DebugInfo object. This behavior is deprecated, use api_util.debug_info() to construct a proper DebugInfo object and propagate it to this function. See https://github.com/jax-ml/jax/issues/26480 for more details."
    );
    deprecations::warn_with_category(&message, "DeprecationWarning", 2_i8)?;
    Ok(DebugInfo::new(
        "missing_debug_info",
        "<missing_debug_info>",
        None,
        ResultPaths::Unknown,
    ))
}

/// Source-spelled compatibility alias for [`missing_debug_info`].
#[track_caller]
pub fn _missing_debug_info(for_what: &str) -> Result<DebugInfo, deprecations::DeprecationError> {
    missing_debug_info(for_what)
}

/// Source spelling retained as a public Rust helper for callers that need the
/// exact clean operation without constructing metadata.
pub fn clean_keystr_arg_names(path: &str) -> String {
    let mut result = String::with_capacity(path.len());
    let mut rest = path;
    while let Some(start) = rest.find("<flat index ") {
        result.push_str(&rest[..start]);
        let after = &rest[start + 12..];
        let Some(end) = after.find('>') else {
            result.push_str(&rest[start..]);
            return result;
        };
        if end == 0 {
            result.push_str(&rest[start..start + 12 + end + 1]);
            rest = &after[end + 1..];
            continue;
        }
        result.push_str(&after[..end]);
        rest = &after[end + 1..];
    }
    result.push_str(rest);
    result
}

fn parse_func_src_info(source: &str) -> Option<(String, BigInt)> {
    // Python's `$` accepts one terminal newline, while `.` does not accept an
    // embedded newline. Do exactly that rather than trimming arbitrary text.
    let source = source.strip_suffix('\n').unwrap_or(source);
    let first_space = source.find(' ')?;
    if first_space == 0 {
        return None;
    }
    let remainder = &source[first_space..];
    let location = remainder.strip_prefix(" at ")?;
    let colon = location.rfind(':')?;
    let filename = &location[..colon];
    let digits = &location[colon + 1..];
    if filename.is_empty()
        || filename.contains('\n')
        || digits.is_empty()
        || !digits.chars().all(is_decimal_digit)
    {
        return None;
    }
    Some((filename.to_owned(), parse_unicode_integer(digits)))
}

fn is_decimal_digit(character: char) -> bool {
    get_general_category(character) == GeneralCategory::DecimalNumber
        && decimal_value(character).is_some()
}

fn decimal_value(character: char) -> Option<u32> {
    if get_general_category(character) != GeneralCategory::DecimalNumber {
        return None;
    }
    let value = character as u32;
    let mut block_start = value;
    while block_start > 0 {
        let previous = char::from_u32(block_start - 1)?;
        if get_general_category(previous) != GeneralCategory::DecimalNumber {
            break;
        }
        block_start -= 1;
    }
    Some((value - block_start) % 10)
}

fn parse_unicode_integer(digits: &str) -> BigInt {
    digits.chars().fold(BigInt::from(0_u8), |value, character| {
        value * 10_u8 + decimal_value(character).expect("validated decimal digit")
    })
}
