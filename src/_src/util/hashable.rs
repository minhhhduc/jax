use super::*;


/// A fallible source `str(closure)` conversion used by dynamic wrappers.
pub trait SourceStrProtocol {
    fn source_str(&self) -> Result<String, SourceError>;
}

/// Explicit metadata and call seam for a source function's `__code__`, name,
/// and invocation.  The code value has its own fallible source equality/hash;
/// Rust function pointers or `TypeId` are deliberately not substituted.
pub trait HashableFunctionCodeProvider: CallableMetadataProvider {
    type Code: HashEqProtocol;
    type Value: ?Sized;
    type CallError;

    fn source_code(&self) -> Result<Arc<Self::Code>, SourceError>;

    fn source_name(&self) -> Result<String, SourceError>;

    fn source_call(
        &self,
        args: &[Arc<Self::Value>],
        kwargs: Arc<RwLock<IndexMap<String, Arc<Self::Value>>>>,
    ) -> Result<Arc<Self::Value>, Self::CallError>;

    /// Construct the source call error for duplicate keyword expansion.
    fn duplicate_keyword_error(&self, name: &str) -> Self::CallError;
}

impl SourceStrProtocol for String {
    fn source_str(&self) -> Result<String, SourceError> {
        Ok(self.clone())
    }
}

impl SourceStrProtocol for str {
    fn source_str(&self) -> Result<String, SourceError> {
        Ok(self.to_owned())
    }
}

impl<T> SourceStrProtocol for &T
where
    T: SourceStrProtocol + ?Sized,
{
    fn source_str(&self) -> Result<String, SourceError> {
        (**self).source_str()
    }
}

impl<T> SourceStrProtocol for Arc<T>
where
    T: SourceStrProtocol + ?Sized,
{
    fn source_str(&self) -> Result<String, SourceError> {
        (**self).source_str()
    }
}

impl<T> HashableFunctionCodeProvider for Arc<T>
where
    T: HashableFunctionCodeProvider + ?Sized,
{
    type Code = T::Code;
    type Value = T::Value;
    type CallError = T::CallError;

    fn source_code(&self) -> Result<Arc<Self::Code>, SourceError> {
        (**self).source_code()
    }

    fn source_name(&self) -> Result<String, SourceError> {
        (**self).source_name()
    }

    fn source_call(
        &self,
        args: &[Arc<Self::Value>],
        kwargs: Arc<RwLock<IndexMap<String, Arc<Self::Value>>>>,
    ) -> Result<Arc<Self::Value>, Self::CallError> {
        (**self).source_call(args, kwargs)
    }

    fn duplicate_keyword_error(&self, name: &str) -> Self::CallError {
        (**self).duplicate_keyword_error(name)
    }
}

struct HashableFunctionState<F: ?Sized, C: ?Sized> {
    f: Arc<F>,
    closure: Arc<C>,
}

/// A source function wrapper whose equality/hash use function code and
/// closure semantics instead of Rust callable identity.
pub struct HashableFunction<F: ?Sized, C: ?Sized> {
    state: Arc<RwLock<HashableFunctionState<F, C>>>,
}

impl<F: ?Sized, C: ?Sized> Clone for HashableFunction<F, C> {
    fn clone(&self) -> Self {
        Self {
            state: Arc::clone(&self.state),
        }
    }
}

impl<F: ?Sized, C: ?Sized> HashableFunction<F, C> {
    /// Construct a wrapper from identity-bearing function and closure handles.
    pub fn new(f: Arc<F>, closure: Arc<C>) -> Self {
        Self {
            state: Arc::new(RwLock::new(HashableFunctionState { f, closure })),
        }
    }

    fn f_handle(&self) -> Arc<F> {
        self.state
            .read()
            .expect("hashable function state lock poisoned")
            .f
            .clone()
    }

    fn closure_handle(&self) -> Arc<C> {
        self.state
            .read()
            .expect("hashable function state lock poisoned")
            .closure
            .clone()
    }

    /// Replace `f` and expose the change through all clone aliases.
    pub fn set_f(&self, f: Arc<F>) {
        let old = {
            let mut state = self
                .state
                .write()
                .expect("hashable function state lock poisoned");
            std::mem::replace(&mut state.f, f)
        };
        drop(old);
    }

    /// Replace `closure` and expose the change through all clone aliases.
    pub fn set_closure(&self, closure: Arc<C>) {
        let old = {
            let mut state = self
                .state
                .write()
                .expect("hashable function state lock poisoned");
            std::mem::replace(&mut state.closure, closure)
        };
        drop(old);
    }
}

impl<F, C> HashableFunction<F, C>
where
    F: HashableFunctionCodeProvider + ?Sized,
    C: ?Sized,
{
    /// Forward a call with an independently-owned ordered kwargs map.
    pub fn call(
        &self,
        args: &[Arc<F::Value>],
        kwargs: &IndexMap<String, Arc<F::Value>>,
    ) -> Result<Arc<F::Value>, F::CallError> {
        let f = self.f_handle();
        let fresh_kwargs = kwargs
            .iter()
            .map(|(key, value)| (key.clone(), Arc::clone(value)))
            .collect::<IndexMap<_, _>>();
        f.source_call(args, Arc::new(RwLock::new(fresh_kwargs)))
    }
}

impl<F, C> HashableFunction<F, C>
where
    F: HashableFunctionCodeProvider + ?Sized,
    C: SourceStrProtocol + ?Sized,
{
    /// Render `<hashable name with closure=...>` in source evaluation order.
    pub fn source_repr(&self) -> Result<String, SourceError> {
        let f = self.f_handle();
        let name = f.source_name()?;
        let closure = self.closure_handle();
        let closure_repr = closure.source_str()?;
        Ok(format!("<hashable {name} with closure={closure_repr}>"))
    }
}

impl<F, C> HashProtocol for HashableFunction<F, C>
where
    F: HashableFunctionCodeProvider + ?Sized,
    C: HashProtocol + ?Sized,
{
    fn source_hash(&self) -> Result<u64, SourceError> {
        let f = self.f_handle();
        let code = f.source_code()?;
        let closure = self.closure_handle();
        // Evaluate the tuple members before either hash callback, matching
        // hash((f.__code__, closure)) and avoiding a state lock callback.
        let code_hash = code.source_hash()?;
        let closure_hash = closure.source_hash()?;
        Ok(cpython_tuple_hash64([code_hash, closure_hash]))
    }

    fn source_identity_token(&self) -> u64 {
        Arc::as_ptr(&self.state) as usize as u64
    }
}

impl<F, C> EqProtocol for HashableFunction<F, C>
where
    F: HashableFunctionCodeProvider + ?Sized,
    C: EqProtocol + ?Sized,
{
    fn source_eq(&self, other: &Self) -> Result<bool, SourceError> {
        let left_f = self.f_handle();
        let left_code = left_f.source_code()?;
        let right_f = other.f_handle();
        let right_code = right_f.source_code()?;
        if !left_code.source_eq(&right_code)? {
            return Ok(false);
        }
        let left_closure = self.closure_handle();
        let right_closure = other.closure_handle();
        left_closure.source_eq(&right_closure)
    }

    fn source_identity(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.state, &other.state)
    }
}

/// Function form of [`HashableFunction::new`].
pub fn hashable_function<F: ?Sized, C: ?Sized>(
    f: Arc<F>,
    closure: Arc<C>,
) -> HashableFunction<F, C> {
    HashableFunction::new(f, closure)
}

struct HashablePartialState<F: ?Sized>
where
    F: HashableFunctionCodeProvider,
{
    f: Arc<F>,
    args: Arc<RwLock<Vec<Arc<F::Value>>>>,
    kwargs: Arc<RwLock<IndexMap<String, Arc<F::Value>>>>,
}

/// A source partial whose hash/equality include code, positional values, and
/// insertion-preserving keyword values.  Keyword hashing uses source-sorted
/// keys, while calls retain the source insertion order.
pub struct HashablePartial<F: ?Sized>
where
    F: HashableFunctionCodeProvider,
{
    state: Arc<RwLock<HashablePartialState<F>>>,
}

impl<F> Clone for HashablePartial<F>
where
    F: HashableFunctionCodeProvider + ?Sized,
{
    fn clone(&self) -> Self {
        Self {
            state: Arc::clone(&self.state),
        }
    }
}

impl<F> HashablePartial<F>
where
    F: HashableFunctionCodeProvider + ?Sized,
{
    /// Construct a partial from identity-bearing arguments and keyword values.
    pub fn new(
        f: Arc<F>,
        args: Vec<Arc<F::Value>>,
        kwargs: IndexMap<String, Arc<F::Value>>,
    ) -> Self {
        Self {
            state: Arc::new(RwLock::new(HashablePartialState {
                f,
                args: Arc::new(RwLock::new(args)),
                kwargs: Arc::new(RwLock::new(kwargs)),
            })),
        }
    }

    fn f_handle(&self) -> Arc<F> {
        self.state
            .read()
            .expect("hashable partial state lock poisoned")
            .f
            .clone()
    }

    fn args_handle(&self) -> Arc<RwLock<Vec<Arc<F::Value>>>> {
        self.state
            .read()
            .expect("hashable partial state lock poisoned")
            .args
            .clone()
    }

    fn kwargs_handle(&self) -> Arc<RwLock<IndexMap<String, Arc<F::Value>>>> {
        self.state
            .read()
            .expect("hashable partial state lock poisoned")
            .kwargs
            .clone()
    }

    fn snapshot_args(&self) -> Vec<Arc<F::Value>> {
        self.args_handle()
            .read()
            .expect("hashable partial args lock poisoned")
            .iter()
            .cloned()
            .collect()
    }

    fn snapshot_kwargs(&self) -> Vec<(String, Arc<F::Value>)> {
        self.kwargs_handle()
            .read()
            .expect("hashable partial kwargs lock poisoned")
            .iter()
            .map(|(key, value)| (key.clone(), Arc::clone(value)))
            .collect()
    }

    fn sorted_kwargs(&self) -> Vec<(String, Arc<F::Value>)> {
        let mut entries = self.snapshot_kwargs();
        entries.sort_by(|left, right| left.0.cmp(&right.0));
        entries
    }

    /// Replace the callable through all clone aliases.
    pub fn set_f(&self, f: Arc<F>) {
        let old = {
            let mut state = self
                .state
                .write()
                .expect("hashable partial state lock poisoned");
            std::mem::replace(&mut state.f, f)
        };
        drop(old);
    }

    /// Return the live positional storage handle.
    pub fn args(&self) -> Arc<RwLock<Vec<Arc<F::Value>>>> {
        self.args_handle()
    }

    /// Return the live insertion-ordered keyword storage handle.
    pub fn kwargs(&self) -> Arc<RwLock<IndexMap<String, Arc<F::Value>>>> {
        self.kwargs_handle()
    }

    /// Replace positional storage through all clone aliases.
    pub fn set_args(&self, args: Vec<Arc<F::Value>>) {
        let old = {
            let mut state = self
                .state
                .write()
                .expect("hashable partial state lock poisoned");
            std::mem::replace(&mut state.args, Arc::new(RwLock::new(args)))
        };
        drop(old);
    }

    /// Replace keyword storage through all clone aliases.
    pub fn set_kwargs(&self, kwargs: IndexMap<String, Arc<F::Value>>) {
        let old = {
            let mut state = self
                .state
                .write()
                .expect("hashable partial state lock poisoned");
            std::mem::replace(&mut state.kwargs, Arc::new(RwLock::new(kwargs)))
        };
        drop(old);
    }

    /// Forward a call after checking duplicate expanded keyword names.
    pub fn call(
        &self,
        args: &[Arc<F::Value>],
        kwargs: &IndexMap<String, Arc<F::Value>>,
    ) -> Result<Arc<F::Value>, F::CallError> {
        let f = self.f_handle();
        let stored_args = self.snapshot_args();
        let mut combined_args = stored_args;
        combined_args.extend(args.iter().cloned());

        let stored_kwargs = self.snapshot_kwargs();
        let mut combined_kwargs = IndexMap::new();
        for (key, value) in stored_kwargs {
            combined_kwargs.insert(key, value);
        }
        for (key, value) in kwargs {
            if combined_kwargs.contains_key(key) {
                return Err(f.duplicate_keyword_error(key));
            }
            combined_kwargs.insert(key.clone(), Arc::clone(value));
        }
        f.source_call(&combined_args, Arc::new(RwLock::new(combined_kwargs)))
    }
}

impl<F> HashProtocol for HashablePartial<F>
where
    F: HashableFunctionCodeProvider + ?Sized,
    F::Value: HashEqProtocol,
{
    fn source_hash(&self) -> Result<u64, SourceError> {
        // Source sorts and snapshots kwargs before reading f.__code__.
        let sorted_kwargs = self.sorted_kwargs();
        let f = self.f_handle();
        let code = f.source_code()?;
        // Tuple members are captured before the first element hash callback.
        let args = self.snapshot_args();
        let code_hash = code.source_hash()?;

        let mut arg_hashes = Vec::with_capacity(args.len());
        for value in args {
            arg_hashes.push(value.source_hash()?);
        }
        let args_hash = cpython_tuple_hash64(arg_hashes);

        let mut pair_hashes = Vec::with_capacity(sorted_kwargs.len());
        for (key, value) in sorted_kwargs {
            let key_hash = key.source_hash()?;
            let value_hash = value.source_hash()?;
            pair_hashes.push(cpython_tuple_hash64([key_hash, value_hash]));
        }
        let kwargs_hash = cpython_tuple_hash64(pair_hashes);
        Ok(cpython_tuple_hash64([code_hash, args_hash, kwargs_hash]))
    }

    fn source_identity_token(&self) -> u64 {
        Arc::as_ptr(&self.state) as usize as u64
    }
}

impl<F> EqProtocol for HashablePartial<F>
where
    F: HashableFunctionCodeProvider + ?Sized,
    F::Value: EqProtocol,
{
    fn source_eq(&self, other: &Self) -> Result<bool, SourceError> {
        let left_code = self.f_handle().source_code()?;
        let right_code = other.f_handle().source_code()?;
        if !left_code.source_eq(&right_code)? {
            return Ok(false);
        }

        let left_args = self.snapshot_args();
        let right_args = other.snapshot_args();
        if left_args.len() != right_args.len() {
            return Ok(false);
        }
        for (left, right) in left_args.iter().zip(right_args.iter()) {
            if !left.source_identity(right) && !left.source_eq(right)? {
                return Ok(false);
            }
        }

        let left_kwargs = self.snapshot_kwargs();
        let right_kwargs = other.snapshot_kwargs();
        if left_kwargs.len() != right_kwargs.len() {
            return Ok(false);
        }
        for (left_key, left_value) in &left_kwargs {
            let Some((_, right_value)) = right_kwargs
                .iter()
                .find(|(right_key, _)| right_key == left_key)
            else {
                return Ok(false);
            };
            if !left_value.source_identity(right_value) && !left_value.source_eq(right_value)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn source_identity(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.state, &other.state)
    }
}

/// Function form of [`HashablePartial::new`].
pub fn hashable_partial<F: HashableFunctionCodeProvider + ?Sized>(
    f: Arc<F>,
    args: Vec<Arc<F::Value>>,
    kwargs: IndexMap<String, Arc<F::Value>>,
) -> HashablePartial<F> {
    HashablePartial::new(f, args, kwargs)
}

struct UnhashableState<T> {
    val: Arc<T>,
}

/// A source value that intentionally does not expose a useful hash operation.
///
/// Clones alias the mutable source field through shared state.  A read copies
/// only the `Arc` handle under a short lock; no user value is cloned or called
/// while that lock is held.
pub struct Unhashable<T> {
    state: Arc<RwLock<UnhashableState<T>>>,
}

impl<T> Clone for Unhashable<T> {
    fn clone(&self) -> Self {
        Self {
            state: Arc::clone(&self.state),
        }
    }
}

impl<T> Unhashable<T> {
    /// Construct an unhashable wrapper around an identity-bearing value.
    pub fn new(val: Arc<T>) -> Self {
        Self {
            state: Arc::new(RwLock::new(UnhashableState { val })),
        }
    }

    /// Construct an unhashable wrapper from an owned value.
    pub fn from_value(val: T) -> Self {
        Self::new(Arc::new(val))
    }

    fn value_handle(&self) -> Arc<T> {
        self.state
            .read()
            .expect("unhashable state lock poisoned")
            .val
            .clone()
    }

    /// Borrow the current source value handle.
    pub fn val(&self) -> Arc<T> {
        self.value_handle()
    }

    /// Replace the source value handle, matching mutable Python field access.
    pub fn set_val(&self, val: Arc<T>) {
        let old = {
            let mut state = self.state.write().expect("unhashable state lock poisoned");
            std::mem::replace(&mut state.val, val)
        };
        drop(old);
    }
}

impl<T> HashProtocol for Unhashable<T> {
    fn source_hash(&self) -> Result<u64, SourceError> {
        Err(SourceError::new(
            SourceErrorClass::TypeError,
            "unhashable type: 'Unhashable'",
        ))
    }

    fn source_identity_token(&self) -> u64 {
        Arc::as_ptr(&self.state) as usize as u64
    }
}

impl<T> EqProtocol for Unhashable<T>
where
    T: EqProtocol,
{
    fn source_eq(&self, other: &Self) -> Result<bool, SourceError> {
        let left = self.value_handle();
        let right = other.value_handle();
        left.source_eq(&right)
    }

    fn source_identity(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.state, &other.state)
    }
}

impl<T> Unhashable<T>
where
    T: EqProtocol,
{
    /// Compare with a hashable wrapper through the underlying source values.
    pub fn source_eq_hashable(&self, other: &Hashable<T>) -> Result<bool, SourceError> {
        let left = self.value_handle();
        let right = other.value_handle();
        left.source_eq(&right)
    }
}

struct HashableState<T> {
    val: Arc<T>,
}

/// A source value whose hash and equality are delegated to `val`.
pub struct Hashable<T> {
    state: Arc<RwLock<HashableState<T>>>,
}

impl<T> Clone for Hashable<T> {
    fn clone(&self) -> Self {
        Self {
            state: Arc::clone(&self.state),
        }
    }
}

impl<T> Hashable<T> {
    /// Construct a hashable wrapper around an identity-bearing value.
    pub fn new(val: Arc<T>) -> Self {
        Self {
            state: Arc::new(RwLock::new(HashableState { val })),
        }
    }

    /// Construct a hashable wrapper from an owned value.
    pub fn from_value(val: T) -> Self {
        Self::new(Arc::new(val))
    }

    fn value_handle(&self) -> Arc<T> {
        self.state
            .read()
            .expect("hashable state lock poisoned")
            .val
            .clone()
    }

    /// Borrow the current source value handle.
    pub fn val(&self) -> Arc<T> {
        self.value_handle()
    }

    /// Replace the source value handle, matching mutable Python field access.
    pub fn set_val(&self, val: Arc<T>) {
        let old = {
            let mut state = self.state.write().expect("hashable state lock poisoned");
            std::mem::replace(&mut state.val, val)
        };
        drop(old);
    }
}

impl<T> HashProtocol for Hashable<T>
where
    T: HashProtocol,
{
    fn source_hash(&self) -> Result<u64, SourceError> {
        self.value_handle().source_hash()
    }

    fn source_identity_token(&self) -> u64 {
        Arc::as_ptr(&self.state) as usize as u64
    }
}

impl<T> EqProtocol for Hashable<T>
where
    T: EqProtocol,
{
    fn source_eq(&self, other: &Self) -> Result<bool, SourceError> {
        let left = self.value_handle();
        let right = other.value_handle();
        left.source_eq(&right)
    }

    fn source_identity(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.state, &other.state)
    }
}

impl<T> Hashable<T>
where
    T: EqProtocol,
{
    /// Compare with an unhashable wrapper through the underlying source values.
    pub fn source_eq_unhashable(&self, other: &Unhashable<T>) -> Result<bool, SourceError> {
        let left = self.value_handle();
        let right = other.value_handle();
        left.source_eq(&right)
    }
}

struct HashableWrapperState<T> {
    x: Arc<T>,
    cached_hash: Option<u64>,
}

/// A source wrapper that caches `hash(x)` once while retaining `x` by handle.
///
/// Construction intentionally catches source hash failures, as the Python
/// implementation does.  Equality is therefore asymmetric in the same way:
/// a left wrapper with a cached hash delegates to `x == other.x`, while a left
/// wrapper without one compares the underlying object identity.
pub struct HashableWrapper<T> {
    state: Arc<RwLock<HashableWrapperState<T>>>,
}

impl<T> Clone for HashableWrapper<T> {
    fn clone(&self) -> Self {
        Self {
            state: Arc::clone(&self.state),
        }
    }
}

impl<T> HashableWrapper<T>
where
    T: HashProtocol,
{
    /// Construct and cache the source hash, swallowing only the source
    /// constructor's catch-all failure behavior.
    pub fn new(x: Arc<T>) -> Self {
        let cached_hash = x.source_hash().ok();
        Self {
            state: Arc::new(RwLock::new(HashableWrapperState { x, cached_hash })),
        }
    }

    /// Construct a wrapper from an owned value.
    pub fn from_value(x: T) -> Self {
        Self::new(Arc::new(x))
    }

    fn x_handle(&self) -> Arc<T> {
        self.state
            .read()
            .expect("hashable wrapper state lock poisoned")
            .x
            .clone()
    }

    fn cached_hash_value(&self) -> Option<u64> {
        self.state
            .read()
            .expect("hashable wrapper state lock poisoned")
            .cached_hash
    }

    /// Borrow the wrapped source value handle.
    pub fn x(&self) -> Arc<T> {
        self.x_handle()
    }

    /// Return the cached source hash, if construction succeeded.
    pub fn cached_hash(&self) -> Option<u64> {
        self.cached_hash_value()
    }

    /// Replace `x` without recomputing the source-cached hash.
    pub fn set_x(&self, x: Arc<T>) {
        let old = {
            let mut state = self
                .state
                .write()
                .expect("hashable wrapper state lock poisoned");
            std::mem::replace(&mut state.x, x)
        };
        drop(old);
    }

    /// Mutate the cached source hash without invoking the wrapped value.
    pub fn set_cached_hash(&self, cached_hash: Option<u64>) {
        let old = {
            let mut state = self
                .state
                .write()
                .expect("hashable wrapper state lock poisoned");
            std::mem::replace(&mut state.cached_hash, cached_hash)
        };
        let _ = old;
    }
}

impl<T> HashProtocol for HashableWrapper<T>
where
    T: HashProtocol,
{
    fn source_hash(&self) -> Result<u64, SourceError> {
        let (cached_hash, x) = {
            let state = self
                .state
                .read()
                .expect("hashable wrapper state lock poisoned");
            (state.cached_hash, Arc::clone(&state.x))
        };
        Ok(cached_hash.unwrap_or_else(|| x.source_identity_token()))
    }
}

impl<T> EqProtocol for HashableWrapper<T>
where
    T: HashProtocol + EqProtocol,
{
    fn source_eq(&self, other: &Self) -> Result<bool, SourceError> {
        let (cached_hash, left) = {
            let state = self
                .state
                .read()
                .expect("hashable wrapper state lock poisoned");
            (state.cached_hash, Arc::clone(&state.x))
        };
        if cached_hash.is_some() {
            let right = other.x_handle();
            left.source_eq(&right)
        } else {
            let right = other.x_handle();
            Ok(left.source_identity(&right))
        }
    }

    fn source_identity(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.state, &other.state)
    }
}

/// Function form of [`Unhashable::from_value`].
pub fn unhashable<T>(value: T) -> Unhashable<T> {
    Unhashable::from_value(value)
}

/// Function form of [`Hashable::from_value`].
pub fn hashable<T>(value: T) -> Hashable<T> {
    Hashable::from_value(value)
}

/// Function form of [`HashableWrapper::from_value`].
pub fn hashable_wrapper<T>(value: T) -> HashableWrapper<T>
where
    T: HashProtocol,
{
    HashableWrapper::from_value(value)
}

/// The shared tuple storage used by [`PyArgs`].  Each element is an identity
/// handle, so reading a value never clones an arbitrary user value.
pub type PyArgsTuple<V> = Arc<[Arc<V>]>;
