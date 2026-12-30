use super::*;


/// Wrap a transformed name using the source's exact formatting operation.
pub fn wrap_name(transform_name: &str, name: &str) -> String {
    format!("{transform_name}({name})")
}

/// A fallible metadata/partial provider for source callable-name helpers.
///
/// Python's `getattr` can return any object, so metadata remains an owned
/// [`CoreIrValue`] rather than being silently converted to a string.  The
/// partial hook models `functools.partial.func`; providers return a borrow so
/// recursive name lookup does not clone or eagerly inspect the wrapped value.
pub trait CallableMetadataProvider {
    /// Look up one attribute with the source `getattr(..., None)` boundary.
    /// `AttributeError` is suppressed by the name helpers; every other error
    /// is propagated unchanged.
    fn callable_attribute(&self, name: &str) -> Result<Option<CoreIrValue>, SourceError>;

    /// Return the wrapped callable when this value represents a partial.
    fn partial_func(&self) -> Result<Option<&dyn CallableMetadataProvider>, SourceError> {
        Ok(None)
    }
}

/// Defaults used by the dynamic metadata reads performed by [`wraps`].
///
/// The provider owns the Python-object semantics for these defaults.  A
/// concrete provider must implement the source `getattr(...) or ""`
/// truthiness boundary for `Doc`; this adapter does not guess falsey values.
#[derive(Clone)]
pub enum WrapsAttributeDefault {
    Doc,
    EmptyDict,
    UnknownModule,
    Fallback(CoreIrValue),
}

/// Fallible seam for the dynamic operations used by `jax._src.util.wraps`.
///
/// Metadata mutation is deliberately expressed as operations rather than as a
/// generic Rust map.  Implementors can therefore retain source object
/// identity and partial mutations without cloning values under a lock.
pub trait CallableWrapsProvider: CallableMetadataProvider {
    /// Read an attribute with the source-specific default and truthiness rule.
    fn wraps_get_attribute(
        &self,
        name: &str,
        default: WrapsAttributeDefault,
    ) -> Result<CoreIrValue, SourceError>;

    /// Read a required callable attribute without applying a default.
    fn wraps_get_required_attribute(&self, name: &str) -> Result<CoreIrValue, SourceError>;

    /// Update `self.__dict__` from `wrapped.__dict__` in source order.
    fn wraps_update_dict(&self, wrapped: &dyn CallableMetadataProvider) -> Result<(), SourceError>;

    /// Write one callable metadata attribute, retaining provider-defined identity.
    fn wraps_set_attribute(&self, name: &str, value: CoreIrValue) -> Result<(), SourceError>;

    /// Format `namestr.format(fun=name)` using the source formatter.
    fn wraps_format_name(
        &self,
        template: &str,
        name: &CoreIrValue,
    ) -> Result<CoreIrValue, SourceError>;

    /// Format `docstr.format(fun=name, doc=doc, **kwargs)` using the source formatter.
    fn wraps_format_doc(
        &self,
        template: &str,
        name: &CoreIrValue,
        doc: &CoreIrValue,
        kwargs: &IndexMap<String, CoreIrValue>,
    ) -> Result<CoreIrValue, SourceError>;

    /// Assign the original callable object to `self.__wrapped__`.
    fn wraps_set_wrapped(&self, wrapped: &dyn CallableMetadataProvider) -> Result<(), SourceError>;
}

impl<T: CallableWrapsProvider + ?Sized> CallableWrapsProvider for &T {
    fn wraps_get_attribute(
        &self,
        name: &str,
        default: WrapsAttributeDefault,
    ) -> Result<CoreIrValue, SourceError> {
        (**self).wraps_get_attribute(name, default)
    }

    fn wraps_get_required_attribute(&self, name: &str) -> Result<CoreIrValue, SourceError> {
        (**self).wraps_get_required_attribute(name)
    }

    fn wraps_update_dict(&self, wrapped: &dyn CallableMetadataProvider) -> Result<(), SourceError> {
        (**self).wraps_update_dict(wrapped)
    }

    fn wraps_set_attribute(&self, name: &str, value: CoreIrValue) -> Result<(), SourceError> {
        (**self).wraps_set_attribute(name, value)
    }

    fn wraps_format_name(
        &self,
        template: &str,
        name: &CoreIrValue,
    ) -> Result<CoreIrValue, SourceError> {
        (**self).wraps_format_name(template, name)
    }

    fn wraps_format_doc(
        &self,
        template: &str,
        name: &CoreIrValue,
        doc: &CoreIrValue,
        kwargs: &IndexMap<String, CoreIrValue>,
    ) -> Result<CoreIrValue, SourceError> {
        (**self).wraps_format_doc(template, name, doc, kwargs)
    }

    fn wraps_set_wrapped(&self, wrapped: &dyn CallableMetadataProvider) -> Result<(), SourceError> {
        (**self).wraps_set_wrapped(wrapped)
    }
}

impl<T: CallableWrapsProvider + ?Sized> CallableWrapsProvider for Arc<T> {
    fn wraps_get_attribute(
        &self,
        name: &str,
        default: WrapsAttributeDefault,
    ) -> Result<CoreIrValue, SourceError> {
        (**self).wraps_get_attribute(name, default)
    }

    fn wraps_get_required_attribute(&self, name: &str) -> Result<CoreIrValue, SourceError> {
        (**self).wraps_get_required_attribute(name)
    }

    fn wraps_update_dict(&self, wrapped: &dyn CallableMetadataProvider) -> Result<(), SourceError> {
        (**self).wraps_update_dict(wrapped)
    }

    fn wraps_set_attribute(&self, name: &str, value: CoreIrValue) -> Result<(), SourceError> {
        (**self).wraps_set_attribute(name, value)
    }

    fn wraps_format_name(
        &self,
        template: &str,
        name: &CoreIrValue,
    ) -> Result<CoreIrValue, SourceError> {
        (**self).wraps_format_name(template, name)
    }

    fn wraps_format_doc(
        &self,
        template: &str,
        name: &CoreIrValue,
        doc: &CoreIrValue,
        kwargs: &IndexMap<String, CoreIrValue>,
    ) -> Result<CoreIrValue, SourceError> {
        (**self).wraps_format_doc(template, name, doc, kwargs)
    }

    fn wraps_set_wrapped(&self, wrapped: &dyn CallableMetadataProvider) -> Result<(), SourceError> {
        (**self).wraps_set_wrapped(wrapped)
    }
}

/// The source `wraps(wrapped, namestr, docstr, **kwargs)` decorator factory.
pub struct WrapsFactory<W: ?Sized> {
    wrapped: Arc<W>,
    namestr: Option<String>,
    docstr: Option<String>,
    kwargs: IndexMap<String, CoreIrValue>,
}

impl<W: ?Sized> Clone for WrapsFactory<W> {
    fn clone(&self) -> Self {
        Self {
            wrapped: Arc::clone(&self.wrapped),
            namestr: self.namestr.clone(),
            docstr: self.docstr.clone(),
            kwargs: self.kwargs.clone(),
        }
    }
}

impl<W: CallableWrapsProvider + ?Sized> WrapsFactory<W> {
    /// Apply the inner wrapper and return the exact same callable handle.
    ///
    /// Source `Exception` failures are swallowed after retaining earlier
    /// mutations, including warning classes because Python warnings inherit
    /// from `Exception` at this boundary.
    pub fn apply(&self, fun: Arc<W>) -> Result<Arc<W>, SourceError> {
        let _ = self.apply_inner(&fun);
        Ok(fun)
    }

    fn apply_inner(&self, fun: &Arc<W>) -> Result<(), SourceError> {
        let original_name = fun_name(self.wrapped.as_ref(), "<unnamed function>")?;
        let doc = self
            .wrapped
            .wraps_get_attribute("__doc__", WrapsAttributeDefault::Doc)?;
        fun.wraps_update_dict(&self.wrapped)?;
        let annotations = self
            .wrapped
            .wraps_get_attribute("__annotations__", WrapsAttributeDefault::EmptyDict)?;
        fun.wraps_set_attribute("__annotations__", annotations)?;

        let assigned_name = match self.namestr.as_deref() {
            Some(template) => fun.wraps_format_name(template, &original_name)?,
            None => original_name.clone(),
        };
        fun.wraps_set_attribute("__name__", assigned_name)?;

        let module = self
            .wrapped
            .wraps_get_attribute("__module__", WrapsAttributeDefault::UnknownModule)?;
        fun.wraps_set_attribute("__module__", module)?;

        let doc = match self.docstr.as_deref() {
            Some(template) => fun.wraps_format_doc(template, &original_name, &doc, &self.kwargs)?,
            None => doc,
        };
        fun.wraps_set_attribute("__doc__", doc)?;

        // Python evaluates the fallback `fun.__name__` before the qualname getattr.
        let fallback = fun.wraps_get_required_attribute("__name__")?;
        let qualname = self
            .wrapped
            .wraps_get_attribute("__qualname__", WrapsAttributeDefault::Fallback(fallback))?;
        fun.wraps_set_attribute("__qualname__", qualname)?;
        fun.wraps_set_wrapped(&self.wrapped)
    }
}

/// Construct the source `wraps` decorator factory.
pub fn wraps<W: CallableWrapsProvider + ?Sized>(
    wrapped: Arc<W>,
    namestr: Option<String>,
    docstr: Option<String>,
    kwargs: IndexMap<String, CoreIrValue>,
) -> WrapsFactory<W> {
    WrapsFactory {
        wrapped,
        namestr,
        docstr,
        kwargs,
    }
}

/// The source `set_module(module)` decorator factory.
///
/// The module is intentionally kept as an arbitrary [`CoreIrValue`].  The
/// source checks only whether it is `None`; validation and metadata identity
/// belong to the callable provider.
#[derive(Clone)]
pub struct SetModuleFactory {
    module: Option<CoreIrValue>,
}

impl SetModuleFactory {
    /// Set `__module__` when present and return the exact callable handle.
    pub fn apply<W: CallableWrapsProvider + ?Sized>(
        &self,
        func: Arc<W>,
    ) -> Result<Arc<W>, SourceError> {
        if let Some(module) = &self.module {
            func.wraps_set_attribute("__module__", Arc::clone(module))?;
        }
        Ok(func)
    }
}

/// Construct the source `set_module(module)` decorator factory.
pub fn set_module(module: Option<CoreIrValue>) -> SetModuleFactory {
    SetModuleFactory { module }
}

impl<T: CallableMetadataProvider + ?Sized> CallableMetadataProvider for &T {
    fn callable_attribute(&self, name: &str) -> Result<Option<CoreIrValue>, SourceError> {
        (**self).callable_attribute(name)
    }

    fn partial_func(&self) -> Result<Option<&dyn CallableMetadataProvider>, SourceError> {
        (**self).partial_func()
    }
}

impl<T: CallableMetadataProvider + ?Sized> CallableMetadataProvider for Arc<T> {
    fn callable_attribute(&self, name: &str) -> Result<Option<CoreIrValue>, SourceError> {
        (**self).callable_attribute(name)
    }

    fn partial_func(&self) -> Result<Option<&dyn CallableMetadataProvider>, SourceError> {
        (**self).partial_func()
    }
}

const UNNAMED_FUNCTION: &str = "<unnamed function>";

fn callable_attribute_or_absent<F: CallableMetadataProvider + ?Sized>(
    fun: &F,
    name: &str,
) -> Result<Option<CoreIrValue>, SourceError> {
    match fun.callable_attribute(name) {
        Ok(value) => Ok(value),
        Err(error) if error.class == crate::_src::core::SourceErrorClass::AttributeError => Ok(None),
        Err(error) => Err(error),
    }
}

/// Return a callable's source `__name__`, retaining arbitrary metadata values.
///
/// A partial without a name recursively uses the source standard default,
/// even when the outer call supplied a custom default.
pub fn fun_name<F: CallableMetadataProvider + ?Sized>(
    fun: &F,
    default_name: &str,
) -> Result<CoreIrValue, SourceError> {
    if let Some(name) = callable_attribute_or_absent(fun, "__name__")? {
        return Ok(name);
    }
    if let Some(partial) = fun.partial_func()? {
        return fun_name(partial, UNNAMED_FUNCTION);
    }
    Ok(Arc::new(default_name.to_owned()))
}

/// Return a callable's source `__qualname__`, with the source fallback order.
pub fn fun_qual_name<F: CallableMetadataProvider + ?Sized>(
    fun: &F,
) -> Result<CoreIrValue, SourceError> {
    if let Some(name) = callable_attribute_or_absent(fun, "__qualname__")? {
        return Ok(name);
    }
    if let Some(partial) = fun.partial_func()? {
        return fun_qual_name(partial);
    }
    fun_name(fun, UNNAMED_FUNCTION)
}

/// Dispatch an axis to the positional or named callback using one source
/// `operator.index` probe. Only a `TypeError` selects the named branch.
pub fn maybe_named_axis<A, T, P, N>(axis: &A, if_pos: P, if_named: N) -> Result<T, SourceError>
where
    A: IndexProtocol + ?Sized,
    P: FnOnce(BigInt) -> Result<T, SourceError>,
    N: FnOnce(&A) -> Result<T, SourceError>,
{
    match axis.source_index() {
        Ok(position) => if_pos(position),
        Err(error) if error.class == crate::_src::core::SourceErrorClass::TypeError => if_named(axis),
        Err(error) => Err(error),
    }
}

/// Configuration seam for [`distributed_debug_log`].  The source reads the
/// current state value before touching the variadic pairs, so the adapter is
/// deliberately fallible and is queried exactly once per call.
pub trait DistributedDebugConfig {
    type Error;

    fn distributed_debug_enabled(&self) -> Result<bool, Self::Error>;
}

impl DistributedDebugConfig for bool {
    type Error = Infallible;

    fn distributed_debug_enabled(&self) -> Result<bool, Self::Error> {
        Ok(*self)
    }
}

impl<C: DistributedDebugConfig + ?Sized> DistributedDebugConfig for &C {
    type Error = C::Error;

    fn distributed_debug_enabled(&self) -> Result<bool, Self::Error> {
        (**self).distributed_debug_enabled()
    }
}

impl<P> DistributedDebugConfig for State<P>
where
    P: NativeConfigProvider,
    P::Value: From<bool> + TryInto<bool>,
    <P::Value as TryInto<bool>>::Error: std::error::Error + Send + Sync + fmt::Display + 'static,
{
    type Error = crate::_src::config::ConfigError<P::Error>;

    fn distributed_debug_enabled(&self) -> Result<bool, Self::Error> {
        self.typed_value::<bool>()
    }
}

/// A typed pair accepted by [`distributed_debug_log`].  The `Result` form is
/// the narrow adapter for source sequence indexing/unpacking: its failure is
/// handled by the source formatting `except` boundary, after earlier lines
/// have been retained.
pub trait DistributedDebugPair {
    fn source_pair_strings(self) -> Result<(String, String), SourceError>;
}

impl<L, V> DistributedDebugPair for (L, V)
where
    L: SourceStrProtocol,
    V: SourceStrProtocol,
{
    fn source_pair_strings(self) -> Result<(String, String), SourceError> {
        let label = self.0.source_str()?;
        let value = self.1.source_str()?;
        Ok((label, value))
    }
}

impl<L, V> DistributedDebugPair for Result<(L, V), SourceError>
where
    L: SourceStrProtocol,
    V: SourceStrProtocol,
{
    fn source_pair_strings(self) -> Result<(String, String), SourceError> {
        self?.source_pair_strings()
    }
}

fn distributed_debug_pair_index_error() -> SourceError {
    SourceError::new(SourceErrorClass::IndexError, "tuple index out of range")
}

/// Format and warning-log distributed diagnostics using the source ordering
/// and exception boundary.  Configuration and logger access are outside the
/// formatting catch; only pair indexing, unpacking, and string conversion are
/// converted into the source fallback lines.
pub fn distributed_debug_log<C, I>(config: &C, pairs: I) -> Result<(), C::Error>
where
    C: DistributedDebugConfig + ?Sized,
    I: IntoIterator,
    I::Item: DistributedDebugPair,
{
    if !config.distributed_debug_enabled()? {
        return Ok(());
    }

    let mut lines = vec!["\nDISTRIBUTED_DEBUG_BEGIN".to_owned()];
    let formatting = (|| -> Result<(), SourceError> {
        let mut pairs = pairs.into_iter();
        let first = pairs
            .next()
            .ok_or_else(distributed_debug_pair_index_error)?;
        let (label, value) = first.source_pair_strings()?;
        lines.push(format!("{label}: {value}"));
        for pair in pairs {
            let (label, value) = pair.source_pair_strings()?;
            lines.push(format!("  {label}: {value}"));
        }
        Ok(())
    })();
    if let Err(error) = formatting {
        lines.push("DISTRIBUTED_DEBUG logging failed!".to_owned());
        lines.push(error.to_string());
    }
    lines.push("DISTRIBUTED_DEBUG_END".to_owned());

    let message = lines.join("\n");
    crate::_src::logging_config::emit_log(
        "jax._src.util",
        crate::_src::logging_config::LogLevel::Warning,
        line!(),
        &message,
    );
    Ok(())
}

/// Canonicalize one source axis without narrowing either the axis or rank.
pub fn canonicalize_axis<I, N>(axis: &I, num_dims: &N) -> Result<BigInt, AxisError>
where
    I: IndexProtocol + ?Sized,
    N: PyIndex + ?Sized,
{
    let axis = axis.source_index().map_err(AxisError::Source)?;
    let num_dims_value = num_dims.to_bigint();
    let lower = -&num_dims_value;
    if axis < lower || axis >= num_dims_value {
        return Err(AxisError::value_error(format!(
            "axis {axis} is out of bounds for array of dimension {}",
            num_dims.source_repr()
        )));
    }
    if axis.sign() == Sign::Minus {
        Ok(axis + num_dims_value)
    } else {
        Ok(axis)
    }
}

const PY_SSIZE_OVERFLOW: &str = "Python int too large to convert to C ssize_t";

/// Canonicalize a scalar, sequence, or `None` axis using the source default
/// `allow_duplicate=False`.
pub fn canonicalize_axis_tuple<N>(axis: AxisInput<'_>, ndim: &N) -> Result<Vec<BigInt>, AxisError>
where
    N: PyIndex + ?Sized,
{
    canonicalize_axis_tuple_with_options(axis, ndim, false)
}

/// Explicit option form shared by the default function and bang macro forms.
pub fn canonicalize_axis_tuple_with_options<N>(
    axis: AxisInput<'_>,
    ndim: &N,
    allow_duplicate: bool,
) -> Result<Vec<BigInt>, AxisError>
where
    N: PyIndex + ?Sized,
{
    let mut canonical = Vec::new();
    match axis {
        AxisInput::None => {
            let ndim_value = ndim.to_bigint();
            if ndim_value.sign() == Sign::Minus {
                return Ok(canonical);
            }
            let max = BigInt::from(isize::MAX);
            if ndim_value > max {
                return Err(AxisError::overflow_error(PY_SSIZE_OVERFLOW));
            }
            let count = usize::try_from(&ndim_value)
                .map_err(|_| AxisError::overflow_error(PY_SSIZE_OVERFLOW))?;
            canonical
                .try_reserve(count)
                .map_err(|error| AxisError::memory_error(error.to_string()))?;
            for value in 0..count {
                canonical.push(BigInt::from(value));
            }
            return Ok(canonical);
        }
        AxisInput::Scalar(value) => {
            canonical
                .try_reserve(1)
                .map_err(|error| AxisError::memory_error(error.to_string()))?;
            canonical.push(canonicalize_axis(value, ndim)?);
        }
        AxisInput::Sequence(sequence) => {
            sequence.visit_indices(&mut |value| {
                canonical
                    .try_reserve(1)
                    .map_err(|error| AxisError::memory_error(error.to_string()))?;
                canonical.push(canonicalize_axis(value, ndim)?);
                Ok(())
            })?;
        }
    }

    if !allow_duplicate {
        for (position, value) in canonical.iter().enumerate() {
            if canonical[..position]
                .iter()
                .any(|previous| previous == value)
            {
                return Err(AxisError::value_error(format!(
                    "repeated axis: {}",
                    axis_tuple_repr(&canonical)
                )));
            }
        }
    }
    Ok(canonical)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum IndexFailure {
    Overflow,
    OutOfRange,
}

/// Normalize a Python sequence index, including negative indices.
///
/// Python converts an index to `Py_ssize_t` before applying negative-index
/// normalization. Keep that boundary explicit so an arbitrary-precision value
/// outside `isize` retains the source overflow diagnostic instead of being
/// conflated with an ordinary out-of-range list index.
pub(super) fn sequence_index<I: PyIndex + ?Sized>(index: &I, len: usize) -> Result<usize, IndexFailure> {
    let original = index.to_bigint();
    if original < BigInt::from(isize::MIN) || original > BigInt::from(isize::MAX) {
        return Err(IndexFailure::Overflow);
    }
    let mut normalized = original.clone();
    if normalized.sign() == Sign::Minus {
        normalized += BigInt::from(len);
    }
    let length = BigInt::from(len);
    if normalized.sign() == Sign::Minus || normalized >= length {
        return Err(IndexFailure::OutOfRange);
    }
    usize::try_from(&normalized).map_err(|_| IndexFailure::OutOfRange)
}

/// Convert a Python slice endpoint to a bounded Rust offset.
pub(super) fn slice_endpoint<I: PyIndex + ?Sized>(endpoint: &I, len: usize) -> usize {
    let endpoint = endpoint.to_bigint();
    let length = BigInt::from(len);
    let bounded = if endpoint.sign() == Sign::Minus {
        let from_end = endpoint + &length;
        if from_end.sign() == Sign::Minus {
            BigInt::from(0_u8)
        } else {
            from_end
        }
    } else if endpoint > length {
        length
    } else {
        endpoint
    };
    usize::try_from(&bounded).expect("bounded Python slice endpoint fits usize")
}

/// Unzip an iterable of pairs into two eagerly collected vectors.
pub fn unzip2<I, T1, T2>(pairs: I) -> (Vec<T1>, Vec<T2>)
where
    I: IntoIterator<Item = (T1, T2)>,
{
    let mut first = Vec::new();
    let mut second = Vec::new();
    for (x, y) in pairs {
        first.push(x);
        second.push(y);
    }
    (first, second)
}

/// Unzip an iterable of triples into three eagerly collected vectors.
pub fn unzip3<I, T1, T2, T3>(triples: I) -> (Vec<T1>, Vec<T2>, Vec<T3>)
where
    I: IntoIterator<Item = (T1, T2, T3)>,
{
    let mut first = Vec::new();
    let mut second = Vec::new();
    let mut third = Vec::new();
    for (x, y, z) in triples {
        first.push(x);
        second.push(y);
        third.push(z);
    }
    (first, second, third)
}

/// Return unique items in encounter order.
///
/// The source implementation is `dict.fromkeys(it).keys()`: constructing the
/// dictionary consumes the input iterable eagerly, while the resulting keys
/// view iterates in insertion order.  A `Vec` is the Rust equivalent of that
/// ordered view for the homogeneous, statically hashable values represented
/// here.  `Hash` and `Eq` are Rust's infallible value protocols; source objects
/// whose dynamic `__hash__`/`__eq__` methods can raise remain outside this
/// static adapter and are not silently represented as fallible callbacks.
pub fn stable_unique<I, T>(items: I) -> Vec<T>
where
    I: IntoIterator<Item = T>,
    T: Eq + Hash + Clone,
{
    let mut seen = HashSet::new();
    let mut unique = Vec::new();
    for item in items {
        if seen.insert(item.clone()) {
            // The source stores one object reference in both dictionary and
            // keys view.  Cloning is the explicit homogeneous Rust value /
            // aliasing adaptation.
            unique.push(item);
        }
    }
    unique
}

/// The source-level hash protocol used by dynamic ordered collections.
///
/// Unlike Rust's [`Hash`] trait, a source `__hash__` implementation can fail.
/// The error is therefore returned unchanged, including its class and cause.
pub trait HashProtocol {
    fn source_hash(&self) -> Result<u64, SourceError>;

    /// Return the stable source identity token used when a wrapper falls back
    /// from a failed hash to object identity.  Ordinary values use their
    /// receiver address; identity-bearing adapters may override it.
    fn source_identity_token(&self) -> u64
    where
        Self: Sized,
    {
        self as *const Self as usize as u64
    }
}

/// The source-level equality protocol used by dynamic ordered collections.
///
/// `source_identity` models Python's identity fast path.  It is deliberately
/// separate from value equality: two references to the same source object are
/// duplicates without invoking `__eq__`, while a hash collision invokes the
/// fallible equality callback.
pub trait EqProtocol {
    fn source_eq(&self, other: &Self) -> Result<bool, SourceError>;

    fn source_identity(&self, other: &Self) -> bool {
        std::ptr::eq(self, other)
    }
}

/// A value that can participate in source-style fallible hash/equality.
pub trait HashEqProtocol: HashProtocol + EqProtocol {}

impl<T> HashEqProtocol for T where T: HashProtocol + EqProtocol {}

impl HashProtocol for String {
    fn source_hash(&self) -> Result<u64, SourceError> {
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        self.hash(&mut hasher);
        Ok(hasher.finish())
    }
}

impl EqProtocol for String {
    fn source_eq(&self, other: &Self) -> Result<bool, SourceError> {
        Ok(self == other)
    }
}

impl<T> HashProtocol for Arc<T>
where
    T: HashProtocol,
{
    fn source_hash(&self) -> Result<u64, SourceError> {
        T::source_hash(self)
    }

    fn source_identity_token(&self) -> u64 {
        T::source_identity_token(self)
    }
}

impl<T> EqProtocol for Arc<T>
where
    T: EqProtocol,
{
    fn source_eq(&self, other: &Self) -> Result<bool, SourceError> {
        T::source_eq(self, other)
    }

    fn source_identity(&self, other: &Self) -> bool {
        T::source_identity(self, other)
    }
}

const CPYTHON_TUPLE_HASH_PRIME_1: u64 = 11_400_714_785_074_694_791;
const CPYTHON_TUPLE_HASH_PRIME_2: u64 = 14_029_467_366_897_019_727;
const CPYTHON_TUPLE_HASH_PRIME_5: u64 = 2_870_177_450_012_600_261;

/// CPython 3.12's 64-bit tuple hash mix, shared with host mesh ordering.
pub(crate) fn cpython_tuple_hash64<I>(values: I) -> u64
where
    I: IntoIterator<Item = u64>,
{
    let mut accumulator = CPYTHON_TUPLE_HASH_PRIME_5;
    let mut length = 0_u64;
    for value in values {
        accumulator = accumulator.wrapping_add(value.wrapping_mul(CPYTHON_TUPLE_HASH_PRIME_2));
        accumulator = accumulator.rotate_left(31);
        accumulator = accumulator.wrapping_mul(CPYTHON_TUPLE_HASH_PRIME_1);
        length = length.wrapping_add(1);
    }
    accumulator = accumulator.wrapping_add(length ^ (CPYTHON_TUPLE_HASH_PRIME_5 ^ 3_527_539));
    if accumulator == u64::MAX {
        1_546_275_796
    } else {
        accumulator
    }
}
