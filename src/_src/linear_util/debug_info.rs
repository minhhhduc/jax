use super::*;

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

pub(super) fn parse_func_src_info(source: &str) -> Option<(String, BigInt)> {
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

/// Callable signature wrapped by [`WrappedFun`].
pub type WrappedCallable = Arc<
    dyn Fn(&[CoreIrValue], &IndexMap<String, CoreIrValue>) -> Result<CoreIrValue, SourceError>
        + Send
        + Sync,
>;

/// Generator-style transform step signature applied by [`WrappedFun::wrap`].
pub type TransformGenerator = Arc<
    dyn Fn(
            WrappedCallable,
            Option<WrappedStore>,
            &[RustTreeAuxValue],
            &[CoreIrValue],
            &IndexMap<String, CoreIrValue>,
        ) -> Result<CoreIrValue, SourceError>
        + Send
        + Sync,
>;

/// Auxiliary store slot attached to one transformation layer of [`WrappedFun`].
#[derive(Clone)]
pub enum WrappedStore {
    Store(Arc<Store<CoreIrValue>>),
    EqualStore(Arc<EqualStore<CoreIrValue>>),
}

impl WrappedStore {
    pub fn store_val(&self, val: CoreIrValue) -> Result<(), StoreException> {
        match self {
            Self::Store(s) => s.store(val),
            Self::EqualStore(s) => s.store_with(val, |old, new| {
                let eq = match (
                    (&**old as &dyn Any).downcast_ref::<RustTreeAuxValue>(),
                    (&**new as &dyn Any).downcast_ref::<RustTreeAuxValue>(),
                ) {
                    (Some(a), Some(b)) => a == b,
                    _ => Arc::ptr_eq(old, new),
                };
                Ok::<bool, std::convert::Infallible>(eq)
            }),
        }
    }

    pub fn val(&self) -> Result<Arc<CoreIrValue>, StoreException> {
        match self {
            Self::Store(s) => s.val(),
            Self::EqualStore(s) => s.val(),
        }
    }

    pub fn reset(&self) {
        match self {
            Self::Store(s) => s.reset(),
            Self::EqualStore(s) => s.reset(),
        }
    }
}

/// Auxiliary-output thunk returned by [`transformation_with_aux2`].
pub type AuxOutThunk = Arc<dyn Fn() -> Result<Arc<CoreIrValue>, StoreException> + Send + Sync>;

/// Represents a function `f` together with stacked transformations, stores,
/// static parameters, optional input type, and [`DebugInfo`].
#[derive(Clone)]
pub struct WrappedFun {
    f_id: usize,
    f: WrappedCallable,
    f_transformed: WrappedCallable,
    transforms: Vec<(usize, String, Vec<RustTreeAuxValue>)>,
    stores: Vec<Option<WrappedStore>>,
    params: Vec<(String, RustTreeAuxValue)>,
    raw_params: IndexMap<String, CoreIrValue>,
    in_type: Option<Vec<AbstractValueRef>>,
    debug_info: DebugInfo,
    name: String,
}

impl WrappedFun {
    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn f_id(&self) -> usize {
        self.f_id
    }

    pub fn transforms(&self) -> &[(usize, String, Vec<RustTreeAuxValue>)] {
        &self.transforms
    }

    pub fn stores(&self) -> &[Option<WrappedStore>] {
        &self.stores
    }

    pub fn params(&self) -> &[(String, RustTreeAuxValue)] {
        &self.params
    }

    pub fn in_type(&self) -> Option<&[AbstractValueRef]> {
        self.in_type.as_deref()
    }

    pub fn debug_info(&self) -> &DebugInfo {
        &self.debug_info
    }

    pub fn wrap(
        &self,
        gen_id: usize,
        gen_name: impl Into<String>,
        gen_fn: TransformGenerator,
        gen_static_args: Vec<RustTreeAuxValue>,
        out_store: Option<WrappedStore>,
    ) -> Self {
        let prev = Arc::clone(&self.f_transformed);
        let static_args_clone = gen_static_args.clone();
        let store_clone = out_store.clone();
        let f_transformed: WrappedCallable = Arc::new(move |args, kwargs| {
            gen_fn(
                Arc::clone(&prev),
                store_clone.clone(),
                &static_args_clone,
                args,
                kwargs,
            )
        });
        let mut transforms = Vec::with_capacity(self.transforms.len() + 1);
        transforms.push((gen_id, gen_name.into(), gen_static_args));
        transforms.extend(self.transforms.iter().cloned());

        let mut stores = Vec::with_capacity(self.stores.len() + 1);
        stores.push(out_store);
        stores.extend(self.stores.iter().cloned());

        Self {
            f_id: self.f_id,
            f: Arc::clone(&self.f),
            f_transformed,
            transforms,
            stores,
            params: self.params.clone(),
            raw_params: self.raw_params.clone(),
            in_type: None,
            debug_info: self.debug_info.clone(),
            name: self.name.clone(),
        }
    }

    pub fn populate_stores(
        &self,
        other_stores: &[Option<WrappedStore>],
    ) -> Result<(), StoreException> {
        for (self_store, other_store) in self.stores.iter().zip(other_stores.iter()) {
            if let (Some(self_s), Some(other_s)) = (self_store, other_store) {
                let val = other_s.val()?;
                self_s.store_val(Arc::clone(&*val))?;
            }
        }
        Ok(())
    }

    pub fn call_wrapped(
        &self,
        args: &[CoreIrValue],
        kwargs: &IndexMap<String, CoreIrValue>,
    ) -> Result<CoreIrValue, SourceError> {
        (self.f_transformed)(args, kwargs)
    }

    pub fn replace_debug_info(&self, dbg: DebugInfo) -> Self {
        let mut cloned = self.clone();
        cloned.debug_info = dbg;
        cloned
    }

    pub fn with_unknown_names(&self) -> Self {
        self.replace_debug_info(self.debug_info.with_unknown_names())
    }
}

impl fmt::Debug for WrappedFun {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("Wrapped function:\n")?;
        for (i, (_, gen_name, args)) in self.transforms.iter().enumerate() {
            writeln!(formatter, "{i}   : {gen_name}   {args:?}")?;
        }
        writeln!(formatter, "Core: {}", self.name)
    }
}

impl PartialEq for WrappedFun {
    fn eq(&self, other: &Self) -> bool {
        let in_type_eq = match (&self.in_type, &other.in_type) {
            (None, None) => true,
            (Some(a), Some(b)) => {
                a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| x.ptr_eq(y))
            }
            _ => false,
        };
        self.f_id == other.f_id
            && self.transforms == other.transforms
            && self.params == other.params
            && in_type_eq
            && self.debug_info == other.debug_info
    }
}

impl Eq for WrappedFun {}

impl Hash for WrappedFun {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.f_id.hash(state);
        self.transforms.hash(state);
        self.params.hash(state);
        if let Some(in_type) = &self.in_type {
            true.hash(state);
            in_type.len().hash(state);
            for aval in in_type {
                aval.allocation_id().hash(state);
            }
        } else {
            false.hash(state);
        }
        self.debug_info.hash(state);
    }
}

/// Source `lu.wrap_init`: wraps a callable into a [`WrappedFun`] with sorted
/// static params and `ResultPaths::Unknown`.
pub fn wrap_init(
    name: impl Into<String>,
    f: WrappedCallable,
    params: Option<IndexMap<String, (CoreIrValue, RustTreeAuxValue)>>,
    debug_info: DebugInfo,
) -> WrappedFun {
    let name = name.into();
    let f_id = Arc::as_ptr(&f) as *const () as usize;
    let mut sorted_params = Vec::new();
    let mut raw_params = IndexMap::new();
    if let Some(params) = params {
        let mut entries: Vec<(String, (CoreIrValue, RustTreeAuxValue))> =
            params.into_iter().collect();
        entries.sort_by(|a, b| a.0.cmp(&b.0));
        for (k, (raw, aux)) in entries {
            sorted_params.push((k.clone(), aux));
            raw_params.insert(k, raw);
        }
    }
    let debug_info = debug_info.replace(DebugInfoReplacement {
        result_paths: Some(ResultPaths::Unknown),
        ..DebugInfoReplacement::default()
    });
    let f_inner = Arc::clone(&f);
    let captured_params = raw_params.clone();
    let f_transformed: WrappedCallable = Arc::new(move |args, kwargs| {
        if captured_params.is_empty() {
            f_inner(args, kwargs)
        } else {
            let mut merged = kwargs.clone();
            for (k, v) in &captured_params {
                merged.insert(k.clone(), Arc::clone(v));
            }
            f_inner(args, &merged)
        }
    });
    WrappedFun {
        f_id,
        f,
        f_transformed,
        transforms: Vec::new(),
        stores: Vec::new(),
        params: sorted_params,
        raw_params,
        in_type: None,
        debug_info,
        name,
    }
}

/// Source `lu.annotate`: attach an optional input type to a [`WrappedFun`].
pub fn annotate(
    fun: &WrappedFun,
    in_type: Option<Vec<AbstractValueRef>>,
) -> Result<WrappedFun, SourceError> {
    if fun.in_type.is_some() {
        return Err(SourceError::new(
            SourceErrorClass::AssertionError,
            "WrappedFun already has an input type",
        ));
    }
    let Some(in_type) = in_type else {
        return Ok(fun.clone());
    };
    let mut annotated = fun.clone();
    annotated.in_type = Some(in_type);
    Ok(annotated)
}

/// Source `lu.transformation2`: attach one transformation layer without a store.
pub fn transformation2(
    gen_id: usize,
    gen_name: impl Into<String>,
    gen_fn: TransformGenerator,
    fun: &WrappedFun,
    gen_static_args: Vec<RustTreeAuxValue>,
) -> WrappedFun {
    fun.wrap(gen_id, gen_name, gen_fn, gen_static_args, None)
}

/// Compatibility entrypoint for the legacy source spelling.
///
/// The Rust boundary accepts the already-normalized [`TransformGenerator`]
/// callback; generator-coroutine adaptation remains at the Python/native
/// caller boundary.
pub fn transformation(
    gen_id: usize,
    gen_name: impl Into<String>,
    gen_fn: TransformGenerator,
    fun: &WrappedFun,
    gen_static_args: Vec<RustTreeAuxValue>,
) -> WrappedFun {
    transformation2(gen_id, gen_name, gen_fn, fun, gen_static_args)
}

/// Source `lu.transformation_with_aux2`: attach one transformation layer with
/// an auxiliary output store and thunk.
pub fn transformation_with_aux2(
    gen_id: usize,
    gen_name: impl Into<String>,
    gen_fn: TransformGenerator,
    fun: &WrappedFun,
    gen_static_args: Vec<RustTreeAuxValue>,
    use_eq_store: bool,
    unk_names: bool,
) -> (WrappedFun, AuxOutThunk) {
    let out_store = if use_eq_store {
        WrappedStore::EqualStore(Arc::new(EqualStore::new()))
    } else {
        WrappedStore::Store(Arc::new(Store::new()))
    };
    let thunk_store = out_store.clone();
    let out_thunk: AuxOutThunk = Arc::new(move || thunk_store.val());
    let mut wrapped = fun.wrap(gen_id, gen_name, gen_fn, gen_static_args, Some(out_store));
    if unk_names {
        wrapped = wrapped.with_unknown_names();
    }
    (wrapped, out_thunk)
}

/// Compatibility entrypoint for the legacy auxiliary-transform spelling.
///
/// The auxiliary value is retained in the wrapped store; callers that need a
/// thunk should use [`transformation_with_aux2`].
pub fn transformation_with_aux(
    gen_id: usize,
    gen_name: impl Into<String>,
    gen_fn: TransformGenerator,
    fun: &WrappedFun,
    gen_static_args: Vec<RustTreeAuxValue>,
) -> WrappedFun {
    transformation_with_aux2(
        gen_id,
        gen_name,
        gen_fn,
        fun,
        gen_static_args,
        false,
        false,
    )
    .0
}

#[derive(Clone, Eq, Hash, PartialEq)]
struct WrappedCacheKey {
    transforms: Vec<(usize, String, Vec<RustTreeAuxValue>)>,
    params: Vec<(String, RustTreeAuxValue)>,
    in_type_ids: Option<Vec<usize>>,
    args: Vec<RustTreeAuxValue>,
    trace_context: RustTreeAuxValue,
}

type WrappedCacheEntry = (CoreIrValue, Vec<Option<WrappedStore>>);

/// Source `lu.cache` equivalent: per-function memoization keyed by
/// transforms, params, input types, static args, and trace context.
#[derive(Default)]
pub struct WrappedFunCache {
    caches: RwLock<HashMap<usize, HashMap<WrappedCacheKey, WrappedCacheEntry>>>,
}

impl WrappedFunCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn call_cached<F>(
        &self,
        fun: &WrappedFun,
        args: Vec<RustTreeAuxValue>,
        trace_context: RustTreeAuxValue,
        compute: F,
    ) -> Result<CoreIrValue, SourceError>
    where
        F: FnOnce(&WrappedFun) -> Result<CoreIrValue, SourceError>,
    {
        let key = WrappedCacheKey {
            transforms: fun.transforms.clone(),
            params: fun.params.clone(),
            in_type_ids: fun
                .in_type
                .as_ref()
                .map(|tys| tys.iter().map(AbstractValueRef::allocation_id).collect()),
            args,
            trace_context,
        };
        if let Some((cached_ans, cached_stores)) = {
            let guard = self.caches.read().expect("WrappedFunCache lock poisoned");
            guard
                .get(&fun.f_id)
                .and_then(|inner| inner.get(&key))
                .map(|(ans, stores)| (Arc::clone(ans), stores.clone()))
        } {
            fun.populate_stores(&cached_stores)
                .map_err(|e| SourceError::new(SourceErrorClass::RuntimeError, e.to_string()))?;
            return Ok(cached_ans);
        }

        let ans = compute(fun)?;
        let old = {
            let mut guard = self.caches.write().expect("WrappedFunCache lock poisoned");
            guard
                .entry(fun.f_id)
                .or_default()
                .insert(key, (Arc::clone(&ans), fun.stores.clone()))
        };
        drop(old);
        Ok(ans)
    }

    pub fn evict_function(&self, f_id: usize) {
        let old = {
            let mut guard = self.caches.write().expect("WrappedFunCache lock poisoned");
            guard.remove(&f_id)
        };
        drop(old);
    }

    pub fn cache_clear(&self) {
        let old = {
            let mut guard = self.caches.write().expect("WrappedFunCache lock poisoned");
            std::mem::take(&mut *guard)
        };
        drop(old);
    }
}
