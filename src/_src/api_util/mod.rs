//! API argument, RustTree, axis, and debug-info helpers from `jax._src.api_util`.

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
pub struct RustTreeLeaf;

impl fmt::Display for RustTreeLeaf {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("rusttree leaf")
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


mod axes_signatures;

pub use self::axes_signatures::*;
