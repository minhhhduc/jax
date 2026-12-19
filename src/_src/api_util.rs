//! API argument, pytree, axis, and debug-info helpers from `jax._src.api_util`.

use std::any::{Any, TypeId};
use std::collections::BTreeSet;
use std::error::Error;
use std::fmt;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::{Arc, Once};

use indexmap::IndexMap;
use jaxlib::python_compat::integer_to_string;
use num_bigint::BigInt;

use super::config::{
    ConfigParseError, SourceStringInput, SourceStringValue, SourceValueDiagnostic,
};
use super::core::{
    ConcreteValueProvider, CoreIrValue, JaxprTuple, SourceError, SourceErrorClass,
    concrete_or_error,
};
use super::deprecations::python_repr;
use super::linear_util::{
    self, AuxOutThunk, DebugInfo, ResultPaths, WrappedCallable, WrappedFun, clean_keystr_arg_names,
};
use super::traceback_util;
use super::tree_util::{
    self, RustTreeAuxValue, RustTreeDef, RustTreeDict, RustTreeList, RustTreeNone, RustTreeTuple,
};
use super::util::{AxisError, SourceStrProtocol};

static REGISTER_EXCLUSION_ONCE: Once = Once::new();

fn ensure_exclusion() {
    REGISTER_EXCLUSION_ONCE.call_once(|| {
        traceback_util::register_exclusion(file!());
    });
}

static FLATTEN_FUN_ID: u8 = 0;
static FLATTEN_FUN_NOKWARGS_ID: u8 = 0;
static ARGNUMS_PARTIAL_ID: u8 = 0;
static PREPEND_STATIC_ARGS_ID: u8 = 0;
static FLAT_OUT_AXES_ID: u8 = 0;

fn transform_id(tag: &'static u8) -> usize {
    std::ptr::from_ref(tag) as usize
}

/// Marker leaf used when constructing dummy trees for `prefix_errors`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct PytreeLeaf;

impl fmt::Display for PytreeLeaf {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("pytree leaf")
    }
}

/// Sentinel marker used for masked static arguments during debug-name extraction.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct StaticArgSentinel;

/// Accepted input forms for [`ensure_index_tuple`].
pub enum IndexTupleInput<'a> {
    Single(isize),
    Slice(&'a [isize]),
}

impl From<isize> for IndexTupleInput<'_> {
    fn from(value: isize) -> Self {
        Self::Single(value)
    }
}

impl<'a> From<&'a [isize]> for IndexTupleInput<'a> {
    fn from(value: &'a [isize]) -> Self {
        Self::Slice(value)
    }
}

impl<'a> From<&'a Vec<isize>> for IndexTupleInput<'a> {
    fn from(value: &'a Vec<isize>) -> Self {
        Self::Slice(value.as_slice())
    }
}

impl<'a, const N: usize> From<&'a [isize; N]> for IndexTupleInput<'a> {
    fn from(value: &'a [isize; N]) -> Self {
        Self::Slice(value.as_slice())
    }
}

/// Convert an index or slice of indices to a `Vec<isize>`.
pub fn ensure_index_tuple<'a>(x: impl Into<IndexTupleInput<'a>>) -> Vec<isize> {
    match x.into() {
        IndexTupleInput::Single(i) => vec![i],
        IndexTupleInput::Slice(items) => items.to_vec(),
    }
}

/// Operations needed after source `concrete_or_error` has selected a value.
///
/// Implementations own the representation boundary: the core layer never
/// guesses how an opaque value supports `operator.index` or iteration.
pub trait EnsureIndexOperations {
    fn source_index(&self, value: &CoreIrValue) -> Result<BigInt, SourceError>;

    fn visit_indices(
        &self,
        value: &CoreIrValue,
        visit: &mut dyn FnMut(&CoreIrValue) -> Result<(), AxisError>,
    ) -> Result<(), AxisError>;
}

/// Input to source `_ensure_index`, including the explicit tracer adapter.
pub struct EnsureIndexInput<'a> {
    pub value: &'a CoreIrValue,
    pub concrete_provider: &'a dyn ConcreteValueProvider,
    pub operations: &'a dyn EnsureIndexOperations,
}

impl<'a> EnsureIndexInput<'a> {
    pub fn new(
        value: &'a CoreIrValue,
        concrete_provider: &'a dyn ConcreteValueProvider,
        operations: &'a dyn EnsureIndexOperations,
    ) -> Self {
        Self {
            value,
            concrete_provider,
            operations,
        }
    }
}

/// Result shape of source `_ensure_index`.
#[derive(Debug)]
pub enum EnsureIndexResult {
    Scalar(BigInt),
    Tuple(Vec<BigInt>),
}

fn axis_error_source(error: AxisError) -> SourceError {
    match error {
        AxisError::Source(error) => error,
        AxisError::ValueError { message } => {
            SourceError::new(SourceErrorClass::ValueError, message)
        }
        AxisError::OverflowError { message } => {
            SourceError::new(SourceErrorClass::OverflowError, message)
        }
        AxisError::MemoryError { message } => {
            SourceError::new(SourceErrorClass::MemoryError, message)
        }
    }
}

fn ensure_index_sequence(
    operations: &dyn EnsureIndexOperations,
    sequence: &CoreIrValue,
) -> Result<Vec<BigInt>, SourceError> {
    let mut values = Vec::new();
    operations
        .visit_indices(sequence, &mut |item| {
            operations
                .source_index(item)
                .map(|value| values.push(value))
                .map_err(AxisError::Source)
        })
        .map_err(axis_error_source)?;
    Ok(values)
}

/// Source `_ensure_index`; concretize first, then use `operator.index`, with
/// only its `TypeError` selecting iteration.
pub fn _ensure_index(input: EnsureIndexInput<'_>) -> Result<EnsureIndexResult, SourceError> {
    let concrete = concrete_or_error(
        None::<fn(&CoreIrValue) -> Result<CoreIrValue, SourceError>>,
        input.value,
        "expected a static index or sequence of indices.",
        input.concrete_provider,
    )?;
    match input.operations.source_index(&concrete) {
        Ok(value) => Ok(EnsureIndexResult::Scalar(value)),
        Err(error) if error.class == SourceErrorClass::TypeError => Ok(EnsureIndexResult::Tuple(
            ensure_index_sequence(input.operations, &concrete)?,
        )),
        Err(error) => Err(error),
    }
}

/// Source `_ensure_index_tuple`; scalar results are wrapped once.
pub fn _ensure_index_tuple(input: EnsureIndexInput<'_>) -> Result<Vec<BigInt>, SourceError> {
    match _ensure_index(input)? {
        EnsureIndexResult::Scalar(value) => Ok(vec![value]),
        EnsureIndexResult::Tuple(values) => Ok(values),
    }
}

/// Accepted input forms for [`ensure_str_tuple`].
pub enum StrTupleInput<'a> {
    Single(&'a str),
    StrSlice(&'a [&'a str]),
    StringSlice(&'a [String]),
}

impl<'a> From<&'a str> for StrTupleInput<'a> {
    fn from(value: &'a str) -> Self {
        Self::Single(value)
    }
}

impl<'a> From<&'a [&'a str]> for StrTupleInput<'a> {
    fn from(value: &'a [&'a str]) -> Self {
        Self::StrSlice(value)
    }
}

impl<'a, const N: usize> From<&'a [&'a str; N]> for StrTupleInput<'a> {
    fn from(value: &'a [&'a str; N]) -> Self {
        Self::StrSlice(value.as_slice())
    }
}

impl<'a> From<&'a [String]> for StrTupleInput<'a> {
    fn from(value: &'a [String]) -> Self {
        Self::StringSlice(value)
    }
}

impl<'a> From<&'a Vec<String>> for StrTupleInput<'a> {
    fn from(value: &'a Vec<String>) -> Self {
        Self::StringSlice(value.as_slice())
    }
}

impl<'a, const N: usize> From<&'a [String; N]> for StrTupleInput<'a> {
    fn from(value: &'a [String; N]) -> Self {
        Self::StringSlice(value.as_slice())
    }
}

/// Convert a string or sequence of strings to a `Vec<String>`.
pub fn ensure_str_tuple<'a>(x: impl Into<StrTupleInput<'a>>) -> Vec<String> {
    match x.into() {
        StrTupleInput::Single(s) => vec![s.to_owned()],
        StrTupleInput::StrSlice(items) => items.iter().map(|s| (*s).to_owned()).collect(),
        StrTupleInput::StringSlice(items) => items.to_vec(),
    }
}

/// A source string value combines source `str` classification with the
/// fallible empty-format operation used for rejected values.
pub trait SourceStrValue: SourceStringValue + SourceStrProtocol {
    /// Source `f"{value}"`, which may differ from `str(value)`.
    fn source_format_empty(&self) -> Result<String, SourceError>;
}

/// A narrow fallible iterable seam for `_ensure_str_tuple`.
pub trait SourceStrIterable {
    type Item: std::ops::Deref;

    fn source_iter(&self) -> Result<super::util::PyArgsMaskIter<'_, Self::Item>, SourceError>;
}

/// Provider-selected input for source `_ensure_str_tuple`.
///
/// The provider performs the source `isinstance(value, str)` decision before
/// exposing either the original string handle or a lazy iterable. This keeps
/// scalar strings, string subclasses, and non-string iterables distinct.
pub trait EnsureStrTupleProvider<H> {
    fn is_string(&self, value: &H) -> Result<bool, SourceError>;

    fn ensure_string(&self, value: H) -> Result<H, SourceError>;

    fn source_iter<'a>(
        &'a self,
        value: &'a H,
    ) -> Result<super::util::PyArgsMaskIter<'a, H>, SourceError>;
}

/// Input to source `_ensure_str_tuple`; branch selection is provider-owned.
pub struct EnsureStrTupleInput<'a, H> {
    pub value: H,
    pub provider: &'a dyn EnsureStrTupleProvider<H>,
}

impl<'a, H> EnsureStrTupleInput<'a, H> {
    pub fn new(value: H, provider: &'a dyn EnsureStrTupleProvider<H>) -> Self {
        Self { value, provider }
    }
}

impl SourceStringValue for String {
    fn source_string_input(&self) -> SourceStringInput<'_> {
        SourceStringInput::ExactString(self)
    }

    fn source_string_diagnostic(&self) -> Result<SourceValueDiagnostic, ConfigParseError> {
        Ok(SourceValueDiagnostic {
            repr: self.clone(),
            type_name: "<class 'str'>".to_owned(),
        })
    }
}

impl SourceStrValue for String {
    fn source_format_empty(&self) -> Result<String, SourceError> {
        Ok(self.clone())
    }
}

impl SourceStringValue for str {
    fn source_string_input(&self) -> SourceStringInput<'_> {
        SourceStringInput::ExactString(self)
    }

    fn source_string_diagnostic(&self) -> Result<SourceValueDiagnostic, ConfigParseError> {
        Ok(SourceValueDiagnostic {
            repr: self.to_owned(),
            type_name: "<class 'str'>".to_owned(),
        })
    }
}

impl SourceStrValue for str {
    fn source_format_empty(&self) -> Result<String, SourceError> {
        Ok(self.to_owned())
    }
}

/// Source `_ensure_str`: accepted strings and subclasses are returned without
/// invoking the fallible conversion protocol.
pub fn _ensure_str<H>(value: H) -> Result<H, SourceError>
where
    H: std::ops::Deref,
    H::Target: SourceStrValue,
{
    match value.deref().source_string_input() {
        SourceStringInput::ExactString(_) | SourceStringInput::StringSubclass(_) => Ok(value),
        SourceStringInput::None | SourceStringInput::Other => {
            let rendered = value.deref().source_format_empty()?;
            Err(SourceError::new(
                SourceErrorClass::TypeError,
                format!("argument is not a string: {rendered}"),
            ))
        }
    }
}

/// Source `_ensure_str_tuple`, selecting the scalar/iterable branch first.
pub fn _ensure_str_tuple<'a, H>(input: EnsureStrTupleInput<'a, H>) -> Result<Vec<H>, SourceError> {
    let EnsureStrTupleInput { value, provider } = input;
    if provider.is_string(&value)? {
        return Ok(vec![value]);
    }
    let mut output = Vec::new();
    for item in provider.source_iter(&value)? {
        output.push(provider.ensure_string(item?)?);
    }
    Ok(output)
}
/// Ensure argnums are within `[-num_args, num_args)` and resolve negative indices.
pub fn ensure_inbounds(
    allow_invalid: bool,
    num_args: usize,
    argnums: &[isize],
) -> Result<Vec<usize>, SourceError> {
    let n = num_args as isize;
    let mut result = Vec::new();
    for &i in argnums {
        if i < -n || i >= n {
            if allow_invalid {
                continue;
            }
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                format!(
                    "Positional argument indices, e.g. for `static_argnums`, must have \
                     value greater than or equal to -len(args) and less than len(args), \
                     but got value {i} for len(args) == {num_args}."
                ),
            ));
        }
        let resolved = i.rem_euclid(n) as usize;
        result.push(resolved);
    }
    Ok(result)
}

/// Hashable key requiring both exact Rust `TypeId` equality and value equality.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct HashableWithStrictTypeEquality {
    pub type_id: TypeId,
    pub val: RustTreeAuxValue,
}

impl HashableWithStrictTypeEquality {
    pub fn new(type_id: TypeId, val: RustTreeAuxValue) -> Self {
        Self { type_id, val }
    }

    pub fn from_value<T>(value: T) -> Self
    where
        T: Eq + Hash + fmt::Debug + Send + Sync + 'static,
    {
        Self {
            type_id: TypeId::of::<T>(),
            val: RustTreeAuxValue::new(value),
        }
    }
}

/// Wrapper that caches equality/hash using a hashable key when available and
/// falls back to `Arc::ptr_eq` identity when not hashable.
#[derive(Clone)]
pub struct WrapHashably {
    pub val: CoreIrValue,
    key: Option<RustTreeAuxValue>,
    hash_val: u64,
}

impl WrapHashably {
    pub fn new(val: CoreIrValue, key: Option<RustTreeAuxValue>) -> Self {
        let hash_val = if let Some(ref key) = key {
            let mut h = DefaultHasher::new();
            key.hash(&mut h);
            h.finish()
        } else {
            Arc::as_ptr(&val) as *const () as usize as u64
        };
        Self { val, key, hash_val }
    }

    pub fn from_core_value(val: CoreIrValue) -> Self {
        let key = try_extract_aux_key(&val);
        Self::new(val, key)
    }

    pub fn is_hashable(&self) -> bool {
        self.key.is_some()
    }
}

impl PartialEq for WrapHashably {
    fn eq(&self, other: &Self) -> bool {
        match (&self.key, &other.key) {
            (Some(a), Some(b)) => a == b,
            _ => Arc::ptr_eq(&self.val, &other.val),
        }
    }
}

impl Eq for WrapHashably {}

impl Hash for WrapHashably {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.hash_val.hash(state);
    }
}

impl fmt::Debug for WrapHashably {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("WrapHashably")
            .field("hashable", &self.key.is_some())
            .field("hash", &self.hash_val)
            .finish()
    }
}

fn try_extract_aux_key(val: &CoreIrValue) -> Option<RustTreeAuxValue> {
    let any_ref: &dyn Any = &**val;
    if let Some(v) = any_ref.downcast_ref::<i64>() {
        return Some(RustTreeAuxValue::new(*v));
    }
    if let Some(v) = any_ref.downcast_ref::<i32>() {
        return Some(RustTreeAuxValue::new(*v));
    }
    if let Some(v) = any_ref.downcast_ref::<isize>() {
        return Some(RustTreeAuxValue::new(*v));
    }
    if let Some(v) = any_ref.downcast_ref::<usize>() {
        return Some(RustTreeAuxValue::new(*v));
    }
    if let Some(v) = any_ref.downcast_ref::<u32>() {
        return Some(RustTreeAuxValue::new(*v));
    }
    if let Some(v) = any_ref.downcast_ref::<u64>() {
        return Some(RustTreeAuxValue::new(*v));
    }
    if let Some(v) = any_ref.downcast_ref::<bool>() {
        return Some(RustTreeAuxValue::new(*v));
    }
    if let Some(v) = any_ref.downcast_ref::<String>() {
        return Some(RustTreeAuxValue::new(v.clone()));
    }
    if let Some(v) = any_ref.downcast_ref::<&'static str>() {
        return Some(RustTreeAuxValue::new(*v));
    }
    if any_ref.downcast_ref::<()>().is_some() {
        return Some(RustTreeAuxValue::none());
    }
    if any_ref.downcast_ref::<RustTreeNone>().is_some() {
        return Some(RustTreeAuxValue::new(RustTreeNone));
    }
    if let Some(v) = any_ref.downcast_ref::<RustTreeAuxValue>() {
        return Some(v.clone());
    }
    if let Some(v) = any_ref.downcast_ref::<RustTreeDef>() {
        return Some(RustTreeAuxValue::new(v.clone()));
    }
    None
}

fn unpack_positional_seq(val: &CoreIrValue) -> Result<Vec<CoreIrValue>, SourceError> {
    let any_ref: &dyn Any = &**val;
    if let Some(t) = any_ref.downcast_ref::<RustTreeTuple>() {
        return Ok(t.0.clone());
    }
    if let Some(t) = any_ref.downcast_ref::<JaxprTuple>() {
        return Ok(t.items().to_vec());
    }
    if let Some(l) = any_ref.downcast_ref::<RustTreeList>() {
        return Ok(l.0.clone());
    }
    if let Some(l) = any_ref.downcast_ref::<Vec<CoreIrValue>>() {
        return Ok(l.clone());
    }
    Err(SourceError::new(
        SourceErrorClass::TypeError,
        "expected a tuple or list of positional arguments",
    ))
}

fn unpack_kwargs_dict(val: &CoreIrValue) -> Result<IndexMap<String, CoreIrValue>, SourceError> {
    let any_ref: &dyn Any = &**val;
    if let Some(dict) = any_ref.downcast_ref::<RustTreeDict>() {
        return Ok(dict
            .0
            .iter()
            .map(|(k, v)| (k.clone(), Arc::clone(v)))
            .collect());
    }
    if let Some(dict) = any_ref.downcast_ref::<IndexMap<String, CoreIrValue>>() {
        return Ok(dict.clone());
    }
    Err(SourceError::new(
        SourceErrorClass::TypeError,
        "expected a dict of keyword arguments",
    ))
}

fn pack_flat_outputs(ans: &CoreIrValue) -> Result<(Vec<CoreIrValue>, RustTreeDef), SourceError> {
    tree_util::tree_flatten(ans, None)
}

fn store_out_tree(
    store: Option<linear_util::WrappedStore>,
    out_tree: RustTreeDef,
) -> Result<(), SourceError> {
    let store = store.ok_or_else(|| {
        SourceError::new(
            SourceErrorClass::RuntimeError,
            "missing auxiliary store in transformation_with_aux2",
        )
    })?;
    store
        .store_val(Arc::new(out_tree))
        .map_err(|e| SourceError::new(SourceErrorClass::RuntimeError, e.to_string()))
}

fn flatten_fun_transform(
    prev: WrappedCallable,
    store: Option<linear_util::WrappedStore>,
    static_args: &[RustTreeAuxValue],
    args_flat: &[CoreIrValue],
    _kwargs: &IndexMap<String, CoreIrValue>,
) -> Result<CoreIrValue, SourceError> {
    let in_tree = static_args
        .first()
        .and_then(|a| a.downcast_ref::<RustTreeDef>())
        .ok_or_else(|| {
            SourceError::new(
                SourceErrorClass::ValueError,
                "missing in_tree in flatten_fun",
            )
        })?;
    let unflat = tree_util::tree_unflatten(in_tree, args_flat.to_vec())?;
    let pair = unpack_positional_seq(&unflat)?;
    if pair.len() != 2 {
        return Err(SourceError::new(
            SourceErrorClass::TypeError,
            format!(
                "flatten_fun expects (args, kwargs) 2-tuple, got {} items",
                pair.len()
            ),
        ));
    }
    let py_args = unpack_positional_seq(&pair[0])?;
    let py_kwargs = unpack_kwargs_dict(&pair[1])?;
    let ans = prev(&py_args, &py_kwargs)?;
    let (leaves, out_tree) = pack_flat_outputs(&ans)?;
    store_out_tree(store, out_tree)?;
    Ok(Arc::new(JaxprTuple::new(leaves)))
}

fn flatten_fun_nokwargs_transform(
    prev: WrappedCallable,
    store: Option<linear_util::WrappedStore>,
    static_args: &[RustTreeAuxValue],
    args_flat: &[CoreIrValue],
    _kwargs: &IndexMap<String, CoreIrValue>,
) -> Result<CoreIrValue, SourceError> {
    let in_tree = static_args
        .first()
        .and_then(|a| a.downcast_ref::<RustTreeDef>())
        .ok_or_else(|| {
            SourceError::new(
                SourceErrorClass::ValueError,
                "missing in_tree in flatten_fun_nokwargs",
            )
        })?;
    let unflat = tree_util::tree_unflatten(in_tree, args_flat.to_vec())?;
    let py_args = unpack_positional_seq(&unflat)?;
    let empty_kwargs = IndexMap::new();
    let ans = prev(&py_args, &empty_kwargs)?;
    let (leaves, out_tree) = pack_flat_outputs(&ans)?;
    store_out_tree(store, out_tree)?;
    Ok(Arc::new(JaxprTuple::new(leaves)))
}

/// Source `api_util.flatten_fun`: unflatten `(args, kwargs)` via `in_tree`,
/// invoke `fun`, flatten outputs, and store `out_tree` into the aux thunk.
pub fn flatten_fun(fun: &WrappedFun, in_tree: RustTreeDef) -> (WrappedFun, AuxOutThunk) {
    ensure_exclusion();
    linear_util::transformation_with_aux2(
        transform_id(&FLATTEN_FUN_ID),
        "flatten_fun",
        Arc::new(flatten_fun_transform),
        fun,
        vec![RustTreeAuxValue::new(in_tree)],
        false,
        true,
    )
}

/// Source `api_util.flatten_fun_nokwargs`: unflatten `args` via `in_tree`,
/// invoke `fun`, flatten outputs, and store `out_tree` into the aux thunk.
pub fn flatten_fun_nokwargs(fun: &WrappedFun, in_tree: RustTreeDef) -> (WrappedFun, AuxOutThunk) {
    ensure_exclusion();
    linear_util::transformation_with_aux2(
        transform_id(&FLATTEN_FUN_NOKWARGS_ID),
        "flatten_fun_nokwargs",
        Arc::new(flatten_fun_nokwargs_transform),
        fun,
        vec![RustTreeAuxValue::new(in_tree)],
        false,
        true,
    )
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct ArgnumsPartialKey {
    dyn_argnums: Vec<usize>,
    fixed_keys: Vec<Option<HashableWithStrictTypeEquality>>,
    num_args: usize,
}

/// Partially apply static arguments to a `WrappedFun` while keeping `dyn_argnums`
/// open as dynamic positional parameters.
pub fn argnums_partial(
    fun: &WrappedFun,
    dyn_argnums: &[isize],
    args: &[CoreIrValue],
    static_aux: Option<&[Option<RustTreeAuxValue>]>,
    require_static_args_hashable: bool,
) -> Result<(WrappedFun, Vec<CoreIrValue>), SourceError> {
    ensure_exclusion();
    if let Some(aux) = static_aux
        && aux.len() != args.len()
    {
        return Err(SourceError::new(
            SourceErrorClass::ValueError,
            format!(
                "static_aux length ({}) does not match args length ({})",
                aux.len(),
                args.len()
            ),
        ));
    }
    let resolved_dyn = ensure_inbounds(false, args.len(), dyn_argnums)?;
    let dyn_set: BTreeSet<usize> = resolved_dyn.iter().copied().collect();

    let mut fixed_args: Vec<CoreIrValue> = Vec::new();
    let mut fixed_keys: Vec<Option<HashableWithStrictTypeEquality>> = Vec::new();
    for (i, arg) in args.iter().enumerate() {
        if dyn_set.contains(&i) {
            continue;
        }
        let type_id = (&**arg as &dyn Any).type_id();
        let aux_opt = static_aux
            .and_then(|s| s[i].clone())
            .or_else(|| try_extract_aux_key(arg));
        if require_static_args_hashable {
            let Some(aux) = aux_opt else {
                return Err(SourceError::new(
                    SourceErrorClass::ValueError,
                    format!(
                        "Non-hashable static arguments are not supported, as this can lead \
                         to unexpected cache-misses. Static argument (index {i}) for \
                         function {} is non-hashable.",
                        fun.name()
                    ),
                ));
            };
            fixed_keys.push(Some(HashableWithStrictTypeEquality::new(type_id, aux)));
        } else {
            fixed_keys.push(None);
        }
        fixed_args.push(Arc::clone(arg));
    }

    let dyn_args: Vec<CoreIrValue> = resolved_dyn.iter().map(|&i| Arc::clone(&args[i])).collect();
    let total_args = args.len();
    let key = ArgnumsPartialKey {
        dyn_argnums: resolved_dyn.clone(),
        fixed_keys,
        num_args: total_args,
    };
    let captured_dyn = resolved_dyn;
    let captured_fixed = fixed_args;
    let transform = Arc::new(
        move |prev: WrappedCallable,
              _store: Option<linear_util::WrappedStore>,
              _static_args: &[RustTreeAuxValue],
              dyn_in: &[CoreIrValue],
              kwargs: &IndexMap<String, CoreIrValue>|
              -> Result<CoreIrValue, SourceError> {
            let mut slots: Vec<Option<CoreIrValue>> = vec![None; total_args];
            for (&idx, arg) in captured_dyn.iter().zip(dyn_in.iter()) {
                slots[idx] = Some(Arc::clone(arg));
            }
            let mut fixed_iter = captured_fixed.iter();
            let mut full_args = Vec::with_capacity(total_args);
            for slot in slots {
                match slot {
                    Some(v) => full_args.push(v),
                    None => full_args.push(Arc::clone(fixed_iter.next().ok_or_else(|| {
                        SourceError::new(
                            SourceErrorClass::AssertionError,
                            "argnums_partial fixed_args exhausted",
                        )
                    })?)),
                }
            }
            if fixed_iter.next().is_some() {
                return Err(SourceError::new(
                    SourceErrorClass::AssertionError,
                    "argnums_partial leftover fixed_args",
                ));
            }
            prev(&full_args, kwargs)
        },
    );
    let wrapped = linear_util::transformation2(
        transform_id(&ARGNUMS_PARTIAL_ID),
        "argnums_partial",
        transform,
        fun,
        vec![RustTreeAuxValue::new(key)],
    );
    Ok((wrapped, dyn_args))
}

/// Source `api_util.argnums_partial2`: partially apply static positional arguments
/// and fixed kwargs onto a [`WrappedCallable`].
pub fn argnums_partial2(
    fun: WrappedCallable,
    dyn_argnums: &[isize],
    args: &[CoreIrValue],
    kwargs: IndexMap<String, CoreIrValue>,
) -> Result<(WrappedCallable, Vec<CoreIrValue>), SourceError> {
    ensure_exclusion();
    let resolved_dyn = ensure_inbounds(false, args.len(), dyn_argnums)?;
    let mut static_slots: Vec<Option<CoreIrValue>> = args.iter().cloned().map(Some).collect();
    let mut dyn_args = Vec::with_capacity(resolved_dyn.len());
    for &i in &resolved_dyn {
        let x = static_slots[i].take().ok_or_else(|| {
            SourceError::new(
                SourceErrorClass::ValueError,
                format!("duplicate index {i} in dyn_argnums"),
            )
        })?;
        dyn_args.push(x);
    }
    let wrapped: WrappedCallable = Arc::new(move |dyn_in, extra_kwargs| {
        let mut full_slots = static_slots.clone();
        for (&i, val) in resolved_dyn.iter().zip(dyn_in.iter()) {
            full_slots[i] = Some(Arc::clone(val));
        }
        let full_args: Vec<CoreIrValue> = full_slots
            .into_iter()
            .map(|slot| {
                slot.ok_or_else(|| {
                    SourceError::new(
                        SourceErrorClass::AssertionError,
                        "argnums_partial2 missing dynamic argument",
                    )
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut merged_kwargs = kwargs.clone();
        for (k, v) in extra_kwargs {
            merged_kwargs.insert(k.clone(), Arc::clone(v));
        }
        fun(&full_args, &merged_kwargs)
    });
    Ok((wrapped, dyn_args))
}

/// Source `api_util.prepend_static_args`: prepend fixed positional arguments
/// before dynamic arguments supplied to the transformed [`WrappedFun`].
pub fn prepend_static_args(fun: &WrappedFun, static_args: Vec<CoreIrValue>) -> WrappedFun {
    ensure_exclusion();
    let keys: Vec<WrapHashably> = static_args
        .iter()
        .cloned()
        .map(WrapHashably::from_core_value)
        .collect();
    let key_len = keys.len();
    let transform = Arc::new(
        move |prev: WrappedCallable,
              _store: Option<linear_util::WrappedStore>,
              _static_args: &[RustTreeAuxValue],
              args: &[CoreIrValue],
              kwargs: &IndexMap<String, CoreIrValue>|
              -> Result<CoreIrValue, SourceError> {
            let mut all_args = Vec::with_capacity(static_args.len() + args.len());
            all_args.extend(static_args.iter().cloned());
            all_args.extend(args.iter().cloned());
            prev(&all_args, kwargs)
        },
    );
    linear_util::transformation2(
        transform_id(&PREPEND_STATIC_ARGS_ID),
        "prepend_static_args",
        transform,
        fun,
        vec![RustTreeAuxValue::new((keys, key_len))],
    )
}

/// Returns a per-leaf boolean donation mask for positional arguments and optional kwargs.
pub fn donation_vector(
    donate_argnums: &[usize],
    donate_argnames: &[String],
    in_tree: &RustTreeDef,
    kws: bool,
) -> Result<Vec<bool>, SourceError> {
    let mut res = Vec::new();
    let (args_tree, kwargs_tree) = if kws {
        let children = tree_util::treedef_children(in_tree);
        if children.len() != 2 {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                format!(
                    "expected (args, kwargs) RustTreeDef with 2 children, got {}",
                    children.len()
                ),
            ));
        }
        (children[0].clone(), Some(children[1].clone()))
    } else {
        (in_tree.clone(), None)
    };

    for (i, arg_td) in args_tree.children().into_iter().enumerate() {
        let donate = donate_argnums.contains(&i);
        res.extend(std::iter::repeat_n(donate, arg_td.num_leaves()));
    }

    if let Some(kw_td) = kwargs_tree {
        let children = kw_td.children();
        if !children.is_empty() {
            let keys = kw_td
                .node_data()
                .and_then(|(_, aux)| aux.downcast_ref::<Vec<String>>())
                .ok_or_else(|| {
                    SourceError::new(
                        SourceErrorClass::ValueError,
                        "expected Dict RustTreeDef for kwargs in donation_vector",
                    )
                })?;
            for (key, val_td) in keys.iter().zip(children) {
                let donate = donate_argnames.contains(key);
                res.extend(std::iter::repeat_n(donate, val_td.num_leaves()));
            }
        }
    }

    Ok(res)
}

/// Shifts donated positional argument indices to account for stripped `static_argnums`.
pub fn rebase_donate_argnums(
    donate_argnums: &[usize],
    static_argnums: &[usize],
) -> Result<Vec<usize>, SourceError> {
    if static_argnums.is_empty() && donate_argnums.is_empty() {
        return Ok(Vec::new());
    }
    let static_sorted: Vec<usize> = static_argnums
        .iter()
        .copied()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let donate_sorted: Vec<usize> = donate_argnums
        .iter()
        .copied()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();

    let mut i = 0;
    let mut j = 0;
    let mut offset = 0;
    let mut out = Vec::with_capacity(donate_sorted.len());
    while j < donate_sorted.len() {
        if i < static_sorted.len() && static_sorted[i] == donate_sorted[j] {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                format!(
                    "`static_argnums` {static_sorted:?} and `donate_argnums` {donate_sorted:?} cannot intersect."
                ),
            ));
        }
        if i < static_sorted.len() && static_sorted[i] < donate_sorted[j] {
            offset += 1;
            i += 1;
        } else {
            out.push(donate_sorted[j] - offset);
            j += 1;
        }
    }
    Ok(out)
}

/// Broadcast an axis-specification prefix tree against a full `RustTreeDef`.
pub fn flatten_axes(
    name: &str,
    treedef: &RustTreeDef,
    axis_tree: &CoreIrValue,
    kws: bool,
    tupled_args: bool,
) -> Result<Vec<CoreIrValue>, SourceError> {
    let (axis_leaves, axis_treedef) = tree_util::none_leaf_registry().flatten(axis_tree, None)?;
    if let Ok(axes) =
        tree_util::broadcast_flattened_prefix_with_treedef(&axis_leaves, &axis_treedef, treedef)
    {
        return Ok(axes);
    }

    let (eff_treedef, eff_axis_tree) = if kws {
        let mut td_children = tree_util::treedef_children(treedef);
        let pair = unpack_positional_seq(axis_tree)?;
        if td_children.is_empty() || pair.is_empty() {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                format!("{name} specification must be a tree prefix of the corresponding value"),
            ));
        }
        (td_children.swap_remove(0), Arc::clone(&pair[0]))
    } else {
        (treedef.clone(), Arc::clone(axis_tree))
    };

    let mut hint = String::new();
    if tupled_args {
        hint.push_str(&format!(
            " Note that {name} that are non-trivial pytrees should always be \
             wrapped in a tuple representing the argument list."
        ));
        if eff_treedef.children().len() == 1 {
            let wrapped = Arc::new(RustTreeTuple(vec![Arc::clone(&eff_axis_tree)])) as CoreIrValue;
            if flatten_axes(name, &eff_treedef, &wrapped, false, false).is_ok() {
                hint.push_str(&format!(
                    " In particular, you're passing in a single argument which \
                     means that {name} might need to be wrapped in \
                     a singleton tuple."
                ));
            }
        }
    }

    let dummy_leaves = vec![Arc::new(PytreeLeaf) as CoreIrValue; eff_treedef.num_leaves()];
    let dummy_tree = tree_util::tree_unflatten(&eff_treedef, dummy_leaves)?;
    let errors = tree_util::prefix_errors(&eff_axis_tree, &dummy_tree, None)?;
    if !errors.is_empty() {
        let details = errors.join("\n  ");
        return Err(SourceError::new(
            SourceErrorClass::ValueError,
            format!(
                "{name} specification must be a tree prefix of the \
                 corresponding value; {hint}\n  Mismatch details ({} found):\n  {details}",
                errors.len()
            ),
        ));
    }

    Err(SourceError::new(
        SourceErrorClass::ValueError,
        format!("{name} specification must be a tree prefix of the corresponding value; {hint}"),
    ))
}

/// Broadcast `out_spec` across the actual return RustTree of `fun`.
pub fn flat_out_axes(
    fun: &WrappedFun,
    out_spec: &CoreIrValue,
) -> Result<(WrappedFun, AuxOutThunk), SourceError> {
    ensure_exclusion();
    let (leaves, treedef) = tree_util::tree_flatten(out_spec, None)?;
    let key_leaves: Vec<WrapHashably> = leaves
        .iter()
        .cloned()
        .map(WrapHashably::from_core_value)
        .collect();
    let td_clone = treedef.clone();
    let leaves_clone = leaves.clone();
    let transform = Arc::new(
        move |prev: WrappedCallable,
              store: Option<linear_util::WrappedStore>,
              _static_args: &[RustTreeAuxValue],
              args: &[CoreIrValue],
              kwargs: &IndexMap<String, CoreIrValue>|
              -> Result<CoreIrValue, SourceError> {
            let ans = prev(args, kwargs)?;
            let spec = tree_util::tree_unflatten(&td_clone, leaves_clone.clone())?;
            let is_none_leaf = |x: &CoreIrValue| {
                x.downcast_ref::<RustTreeNone>().is_some() || x.downcast_ref::<()>().is_some()
            };
            let spec_flat = match tree_util::broadcast_prefix(&spec, &ans, Some(&is_none_leaf)) {
                Ok(flat) => flat,
                Err(_) => {
                    let errors = tree_util::prefix_errors(&spec, &ans, Some(&is_none_leaf))?;
                    let first = errors
                        .into_iter()
                        .next()
                        .unwrap_or_else(|| "pmap out_axes mismatch".to_owned());
                    return Err(SourceError::new(
                        SourceErrorClass::ValueError,
                        format!(
                            "{first}\n\nThe full pytree is the output of the pmapped function. Ensure \
                             that the `out_axes` argument to `pmap` is a pytree prefix of the \
                             pmapped function's output."
                        ),
                    ));
                }
            };
            let store = store.ok_or_else(|| {
                SourceError::new(
                    SourceErrorClass::RuntimeError,
                    "missing auxiliary store in flat_out_axes",
                )
            })?;
            store
                .store_val(Arc::new(RustTreeTuple(spec_flat)))
                .map_err(|e| SourceError::new(SourceErrorClass::RuntimeError, e.to_string()))?;
            Ok(ans)
        },
    );
    let (wrapped, out_thunk) = linear_util::transformation_with_aux2(
        transform_id(&FLAT_OUT_AXES_ID),
        "flat_out_axes",
        transform,
        fun,
        vec![RustTreeAuxValue::new((key_leaves, treedef))],
        false,
        false,
    );
    Ok((wrapped, out_thunk))
}

/// Argument-passing kind equivalent to Python `inspect.Parameter.kind`.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum ParameterKind {
    PositionalOnly,
    PositionalOrKeyword,
    VarPositional,
    KeywordOnly,
    VarKeyword,
}

impl ParameterKind {
    fn is_positional(self) -> bool {
        matches!(self, Self::PositionalOnly | Self::PositionalOrKeyword)
    }

    fn is_keyword(self) -> bool {
        matches!(self, Self::PositionalOrKeyword | Self::KeywordOnly)
    }

    fn is_invalid_keyword(self) -> bool {
        matches!(self, Self::PositionalOnly | Self::VarPositional)
    }
}

/// Static description of one parameter in a Rust/JAX function signature.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct ParameterSpec {
    pub name: String,
    pub kind: ParameterKind,
    pub has_default: bool,
}

impl ParameterSpec {
    pub fn new(name: impl Into<String>, kind: ParameterKind) -> Self {
        Self {
            name: name.into(),
            kind,
            has_default: false,
        }
    }

    /// Mark this parameter as having a Python default value.
    pub const fn with_default(mut self, has_default: bool) -> Self {
        self.has_default = has_default;
        self
    }
}

/// Static function signature metadata replacing runtime Python `inspect.Signature`.
#[derive(Clone, Debug, Default, Eq, Hash, PartialEq)]
pub struct FunctionSignature {
    pub params: Vec<ParameterSpec>,
}

impl FunctionSignature {
    pub fn new(params: Vec<ParameterSpec>) -> Self {
        Self { params }
    }
}

fn argnums_tuple_repr(argnums: &[BigInt]) -> Result<String, SourceError> {
    let rendered = argnums
        .iter()
        .map(|argnum| {
            integer_to_string(argnum)
                .map_err(|error| SourceError::new(SourceErrorClass::ValueError, error.to_string()))
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(match rendered.as_slice() {
        [] => "()".to_owned(),
        [argnum] => format!("({},)", argnum),
        _ => format!("({})", rendered.join(", ")),
    })
}

fn argnames_set_repr<'a>(argnames: impl Iterator<Item = &'a str>) -> String {
    let names: BTreeSet<&str> = argnames.collect();
    if names.is_empty() {
        "set()".to_owned()
    } else {
        format!(
            "{{{}}}",
            names
                .iter()
                .map(|name| python_repr(name))
                .collect::<Vec<_>>()
                .join(", ")
        )
    }
}

/// Source `_validate_argnums` over unbounded Python-style integer indices.
pub fn _validate_argnums(
    sig: &FunctionSignature,
    argnums: &[BigInt],
    argnums_name: &str,
) -> Result<(), SourceError> {
    let mut n_pos_args = BigInt::from(0_u8);
    for param in &sig.params {
        if param.kind.is_positional() {
            n_pos_args += 1_u8;
        } else if param.kind == ParameterKind::VarPositional {
            return Ok(());
        }
    }
    if let (Some(min_idx), Some(max_idx)) = (argnums.iter().min(), argnums.iter().max())
        && (-min_idx.clone() > n_pos_args || max_idx >= &n_pos_args)
    {
        let argnums_repr = argnums_tuple_repr(argnums)?;
        return Err(SourceError::new(
            SourceErrorClass::ValueError,
            format!(
                "Jitted function has {argnums_name}={argnums_repr}, but only accepts {n_pos_args} positional arguments."
            ),
        ));
    }
    Ok(())
}

fn validate_argnums(
    sig: &FunctionSignature,
    argnums: &[isize],
    argnums_name: &str,
) -> Result<(), SourceError> {
    let argnums: Vec<BigInt> = argnums.iter().copied().map(BigInt::from).collect();
    _validate_argnums(sig, &argnums, argnums_name)
}

/// Source `_validate_argnames`, including positional-only precedence and set
/// deduplication in its diagnostics.
pub fn _validate_argnames(
    sig: &FunctionSignature,
    argnames: &[String],
    argnames_name: &str,
) -> Result<(), SourceError> {
    let mut var_kwargs = false;
    let mut valid_kwargs: BTreeSet<&str> = BTreeSet::new();
    let mut invalid_kwargs: BTreeSet<&str> = BTreeSet::new();
    for param in &sig.params {
        if param.kind.is_keyword() {
            valid_kwargs.insert(param.name.as_str());
        } else if param.kind == ParameterKind::VarKeyword {
            var_kwargs = true;
        } else if param.kind.is_invalid_keyword() {
            invalid_kwargs.insert(param.name.as_str());
        }
    }
    let bad_pos = argnames
        .iter()
        .map(String::as_str)
        .filter(|name| invalid_kwargs.contains(name))
        .collect::<BTreeSet<_>>();
    if !bad_pos.is_empty() {
        return Err(SourceError::new(
            SourceErrorClass::ValueError,
            format!(
                "Jitted function has invalid argnames {} in {argnames_name}. \
                 These are positional-only",
                argnames_set_repr(bad_pos.iter().copied())
            ),
        ));
    }
    if var_kwargs {
        return Ok(());
    }
    let missing = argnames
        .iter()
        .map(String::as_str)
        .filter(|name| !valid_kwargs.contains(name))
        .collect::<BTreeSet<_>>();
    if !missing.is_empty() {
        return Err(SourceError::new(
            SourceErrorClass::ValueError,
            format!(
                "Jitted function has invalid argnames {} in {argnames_name}. \
                 Function does not take these args.",
                argnames_set_repr(missing.iter().copied())
            ),
        ));
    }
    Ok(())
}

fn validate_argnames(
    sig: &FunctionSignature,
    argnames: &[String],
    argnames_name: &str,
) -> Result<(), SourceError> {
    _validate_argnames(sig, argnames, argnames_name)
}

/// Source `_assert_no_intersection`.
pub fn _assert_no_intersection(
    static_argnames: &[String],
    donate_argnames: &[String],
) -> Result<(), SourceError> {
    let static_names: BTreeSet<&str> = static_argnames.iter().map(String::as_str).collect();
    let intersection: BTreeSet<&str> = donate_argnames
        .iter()
        .map(String::as_str)
        .filter(|name| static_names.contains(name))
        .collect();
    if !intersection.is_empty() {
        return Err(SourceError::new(
            SourceErrorClass::ValueError,
            format!(
                "static_argnames and donate_argnames cannot intersect. Argument names {} appear in both static_argnames and donate_argnames",
                argnames_set_repr(intersection.iter().copied())
            ),
        ));
    }
    Ok(())
}

/// Infer missing `argnums` or `argnames` from a [`FunctionSignature`].
pub fn infer_argnums_and_argnames(
    sig: &FunctionSignature,
    argnums: Option<&[isize]>,
    argnames: Option<&[String]>,
) -> (Vec<isize>, Vec<String>) {
    match (argnums, argnames) {
        (None, None) => (Vec::new(), Vec::new()),
        (Some(nums), Some(names)) => (nums.to_vec(), names.to_vec()),
        (None, Some(names)) => {
            let inferred_nums = sig
                .params
                .iter()
                .enumerate()
                .filter_map(|(i, p)| {
                    if p.kind == ParameterKind::PositionalOrKeyword
                        && names.iter().any(|n| n == &p.name)
                    {
                        Some(i as isize)
                    } else {
                        None
                    }
                })
                .collect();
            (inferred_nums, names.to_vec())
        }
        (Some(nums), None) => {
            let num_params = sig.params.len() as isize;
            let inferred_names = sig
                .params
                .iter()
                .enumerate()
                .filter_map(|(i, p)| {
                    let idx = i as isize;
                    if p.kind == ParameterKind::PositionalOrKeyword
                        && (nums.contains(&idx) || nums.contains(&(idx - num_params)))
                    {
                        Some(p.name.clone())
                    } else {
                        None
                    }
                })
                .collect();
            (nums.to_vec(), inferred_names)
        }
    }
}

/// Return type of [`resolve_argnums`]:
/// `(donate_argnums, donate_argnames, static_argnums, static_argnames)`.
pub type ResolvedArgnums = (Vec<usize>, Vec<String>, Vec<usize>, Vec<String>);

/// Validate and complete `(donate_argnums, donate_argnames, static_argnums, static_argnames)`.
pub fn resolve_argnums(
    fun_name: &str,
    signature: Option<&FunctionSignature>,
    donate_argnums: Option<&[isize]>,
    donate_argnames: Option<&[String]>,
    static_argnums: Option<&[isize]>,
    static_argnames: Option<&[String]>,
) -> Result<ResolvedArgnums, SourceError> {
    let (d_nums, d_names, s_nums, s_names) = match signature {
        None => {
            if donate_argnames.is_some() {
                return Err(SourceError::new(
                    SourceErrorClass::ValueError,
                    format!(
                        "Getting the signature of function {fun_name} failed. \
                         Pass donate_argnums instead of donate_argnames."
                    ),
                ));
            }
            let s_nums: Vec<usize> = static_argnums
                .unwrap_or(&[])
                .iter()
                .map(|&i| {
                    usize::try_from(i).map_err(|_| {
                        SourceError::new(
                            SourceErrorClass::ValueError,
                            format!("negative static_argnums {i} requires a known signature"),
                        )
                    })
                })
                .collect::<Result<_, _>>()?;
            let d_nums: Vec<usize> = donate_argnums
                .unwrap_or(&[])
                .iter()
                .map(|&i| {
                    usize::try_from(i).map_err(|_| {
                        SourceError::new(
                            SourceErrorClass::ValueError,
                            format!("negative donate_argnums {i} requires a known signature"),
                        )
                    })
                })
                .collect::<Result<_, _>>()?;
            (
                d_nums,
                Vec::new(),
                s_nums,
                static_argnames.map(ToOwned::to_owned).unwrap_or_default(),
            )
        }
        Some(sig) => {
            let (s_raw, s_names) = infer_argnums_and_argnames(sig, static_argnums, static_argnames);
            let (d_raw, d_names) = infer_argnums_and_argnames(sig, donate_argnums, donate_argnames);
            validate_argnums(sig, &s_raw, "static_argnums")?;
            validate_argnames(sig, &s_names, "static_argnames")?;
            validate_argnums(sig, &d_raw, "donate_argnums")?;
            validate_argnames(sig, &d_names, "donate_argnames")?;

            let has_var_pos = sig
                .params
                .iter()
                .any(|p| p.kind == ParameterKind::VarPositional);
            let n_pos_args = sig.params.iter().filter(|p| p.kind.is_positional()).count();
            let resolve_list = |raw: &[isize]| -> Result<Vec<usize>, SourceError> {
                raw.iter()
                    .map(|&i| {
                        if !has_var_pos && n_pos_args > 0 && i < 0 {
                            Ok(i.rem_euclid(n_pos_args as isize) as usize)
                        } else {
                            usize::try_from(i).map_err(|_| {
                                SourceError::new(
                                    SourceErrorClass::ValueError,
                                    format!("invalid negative argnum {i}"),
                                )
                            })
                        }
                    })
                    .collect()
            };
            (
                resolve_list(&d_raw)?,
                d_names,
                resolve_list(&s_raw)?,
                s_names,
            )
        }
    };

    _assert_no_intersection(&s_names, &d_names)?;

    Ok((d_nums, d_names, s_nums, s_names))
}

/// Default no-op API hook matching `api_util.api_hook`.
pub fn api_hook<T>(fun: T, _tag: &str) -> T {
    fun
}

fn static_arg_indices(args_len: usize, static_argnums: &[BigInt]) -> BTreeSet<usize> {
    let zero = BigInt::from(0_u8);
    let length = BigInt::from(args_len);
    static_argnums
        .iter()
        .filter_map(|argnum| {
            let normalized = if argnum < &zero {
                argnum + &length
            } else {
                argnum.clone()
            };
            if normalized >= zero && normalized < length {
                usize::try_from(normalized).ok()
            } else {
                None
            }
        })
        .collect()
}

fn bind_non_static_args(
    signature: &FunctionSignature,
    args: &[CoreIrValue],
    kwargs: &IndexMap<String, CoreIrValue>,
) -> Option<Vec<(String, CoreIrValue)>> {
    let positional: Vec<&ParameterSpec> = signature
        .params
        .iter()
        .filter(|parameter| parameter.kind.is_positional())
        .collect();
    let var_positional = signature
        .params
        .iter()
        .find(|parameter| parameter.kind == ParameterKind::VarPositional);
    let var_keyword = signature
        .params
        .iter()
        .find(|parameter| parameter.kind == ParameterKind::VarKeyword);

    if var_positional.is_none() && args.len() > positional.len() {
        return None;
    }

    let positional_count = positional.len().min(args.len());
    let mut supplied = BTreeSet::new();
    for parameter in positional.iter().take(positional_count) {
        supplied.insert(parameter.name.as_str());
    }

    let parameter_by_name: std::collections::HashMap<&str, &ParameterSpec> = signature
        .params
        .iter()
        .filter(|parameter| {
            !matches!(
                parameter.kind,
                ParameterKind::VarPositional | ParameterKind::VarKeyword
            )
        })
        .map(|parameter| (parameter.name.as_str(), parameter))
        .collect();
    let mut var_keyword_has_values = false;
    for name in kwargs.keys() {
        if let Some(parameter) = parameter_by_name.get(name.as_str()) {
            match parameter.kind {
                ParameterKind::PositionalOnly => {
                    var_keyword?;
                    if !supplied.contains(parameter.name.as_str()) {
                        return None;
                    }
                    var_keyword_has_values = true;
                }
                ParameterKind::PositionalOrKeyword => {
                    if supplied.contains(name.as_str()) {
                        return None;
                    }
                    supplied.insert(parameter.name.as_str());
                }
                ParameterKind::KeywordOnly => {
                    supplied.insert(parameter.name.as_str());
                }
                ParameterKind::VarKeyword | ParameterKind::VarPositional => unreachable!(),
            }
        } else if var_keyword.is_some() {
            var_keyword_has_values = true;
        } else {
            return None;
        }
    }

    for parameter in &signature.params {
        if matches!(
            parameter.kind,
            ParameterKind::PositionalOnly
                | ParameterKind::PositionalOrKeyword
                | ParameterKind::KeywordOnly
        ) && !supplied.contains(parameter.name.as_str())
            && !parameter.has_default
        {
            return None;
        }
    }

    let mut bound_names = supplied;
    if args.len() > positional.len() {
        bound_names.insert(
            var_positional
                .expect("checked that a variadic positional parameter exists")
                .name
                .as_str(),
        );
    }
    if var_keyword_has_values {
        bound_names.insert(
            var_keyword
                .expect("checked that a variadic keyword parameter exists")
                .name
                .as_str(),
        );
    }

    let mut bound = Vec::new();
    for (index, parameter) in positional.iter().take(positional_count).enumerate() {
        if !kwargs.contains_key(&parameter.name) {
            bound.push((parameter.name.clone(), Arc::clone(&args[index])));
        }
    }
    if args.len() > positional.len() {
        let start = positional.len();
        let values = args[start..].iter().map(Arc::clone).collect();
        let var_positional_name = var_positional
            .expect("checked that a variadic positional parameter exists")
            .name
            .clone();
        if !kwargs.contains_key(&var_positional_name) {
            bound.push((var_positional_name, Arc::new(RustTreeTuple(values))));
        }
    }

    let var_keyword_name = var_keyword.map(|parameter| parameter.name.as_str());
    let mut sorted_kwargs: Vec<(&String, &CoreIrValue)> = kwargs.iter().collect();
    sorted_kwargs.sort_by(|left, right| left.0.cmp(right.0));
    for (name, value) in sorted_kwargs {
        let output_name = if bound_names.contains(name.as_str()) {
            name.clone()
        } else {
            format!(
                "{}['{}']",
                var_keyword_name.expect("unknown keyword requires **kwargs"),
                name
            )
        };
        bound.push((output_name, Arc::clone(value)));
    }
    Some(bound)
}

/// Source `_non_static_arg_names`, using Python signature binding when possible.
pub fn _non_static_arg_names(
    signature: Option<&FunctionSignature>,
    args: &[CoreIrValue],
    kwargs: &IndexMap<String, CoreIrValue>,
    static_argnums: &[BigInt],
    static_argnames: &[String],
) -> Result<Vec<String>, SourceError> {
    let static_nums = static_arg_indices(args.len(), static_argnums);
    let static_names: BTreeSet<&str> = static_argnames.iter().map(String::as_str).collect();
    let static_sentinel = Arc::new(StaticArgSentinel) as CoreIrValue;

    let args_marked: Vec<CoreIrValue> = args
        .iter()
        .enumerate()
        .map(|(i, x)| {
            if static_nums.contains(&i) {
                Arc::clone(&static_sentinel)
            } else {
                Arc::clone(x)
            }
        })
        .collect();
    let kwargs_marked: IndexMap<String, CoreIrValue> = kwargs
        .iter()
        .map(|(k, v)| {
            let val = if static_names.contains(k.as_str()) {
                Arc::clone(&static_sentinel)
            } else {
                Arc::clone(v)
            };
            (k.clone(), val)
        })
        .collect();

    let ordered_args =
        signature.and_then(|sig| bind_non_static_args(sig, &args_marked, &kwargs_marked));

    let final_ordered = ordered_args.unwrap_or_else(|| {
        let mut out = vec![(
            "args".to_owned(),
            Arc::new(RustTreeTuple(args_marked)) as CoreIrValue,
        )];
        let mut kw: Vec<(&String, &CoreIrValue)> = kwargs_marked
            .iter()
            .filter(|(_, v)| v.downcast_ref::<StaticArgSentinel>().is_none())
            .collect();
        kw.sort_by(|a, b| a.0.cmp(b.0));
        for (k, v) in kw {
            out.push((format!("kwargs['{k}']"), Arc::clone(v)));
        }
        out
    });

    let mut arg_names = Vec::new();
    let reg = tree_util::tracing_registry();
    for (name, val) in final_ordered {
        let (pairs, _) = reg.flatten_with_path(&val, None)?;
        for (path, leaf) in pairs {
            if leaf.downcast_ref::<StaticArgSentinel>().is_none() {
                let key_str = tree_util::keystr(&path, false, "");
                arg_names.push(format!("{name}{}", clean_keystr_arg_names(&key_str)));
            }
        }
    }
    Ok(arg_names)
}

/// Construct [`DebugInfo`] for a function given example positional/keyword args
/// and optional [`FunctionSignature`].
#[allow(clippy::too_many_arguments)]
pub fn debug_info(
    traced_for: &str,
    func_src_info: &str,
    signature: Option<&FunctionSignature>,
    args: &[CoreIrValue],
    kwargs: &IndexMap<String, CoreIrValue>,
    static_argnums: &[isize],
    static_argnames: &[String],
    result_paths: ResultPaths,
) -> Result<DebugInfo, SourceError> {
    let static_argnums: Vec<BigInt> = static_argnums.iter().copied().map(BigInt::from).collect();
    let names = _non_static_arg_names(signature, args, kwargs, &static_argnums, static_argnames)?;
    Ok(DebugInfo::new(
        traced_for,
        func_src_info,
        Some(names),
        result_paths,
    ))
}

/// Internal floating-point diagnostic payload raised when NaN/Inf debugging
/// detects invalid values inside JIT outputs.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct InternalFloatingPointError {
    pub name: String,
    pub ty: String,
}

impl InternalFloatingPointError {
    pub fn new(name: impl Into<String>, ty: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            ty: ty.into(),
        }
    }
}

impl fmt::Display for InternalFloatingPointError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "invalid {} value encountered in {}",
            self.ty, self.name
        )
    }
}

impl Error for InternalFloatingPointError {}
