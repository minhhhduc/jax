use super::*;


/// One borrowed-source dictionary key/value pair represented by identity
/// handles.
pub type PyArgsPair<K, V> = (Arc<K>, Arc<V>);

/// The aliased, insertion-ordered keyword storage used by [`PyArgs`].
pub type PyArgsDict<K, V> = Arc<RwLock<IndexMap<Arc<K>, Arc<V>>>>;

/// A source-protocol output dictionary.  Unlike [`PyArgsDict`], it stores
/// each incoming source hash once and never recollects through Rust `Hash` or
/// `Eq`, so dynamic source relations remain authoritative.
pub type PyArgsProtocolDict<K, V> = Arc<RwLock<Vec<PyArgsProtocolEntry<K, V>>>>;

/// One insertion-ordered source-protocol dictionary entry.
#[derive(Clone, Debug)]
pub struct PyArgsProtocolEntry<K, V> {
    pub key: Arc<K>,
    pub value: Arc<V>,
    pub source_hash: u64,
}

/// Fresh output of a dynamic source-protocol operation.
#[derive(Clone, Debug)]
pub struct PyArgsProtocol<K, V> {
    args: PyArgsTuple<V>,
    kwargs: PyArgsProtocolDict<K, V>,
}

impl<K, V> PyArgsProtocol<K, V> {
    fn from_parts(args: Vec<Arc<V>>, kwargs: Vec<PyArgsProtocolEntry<K, V>>) -> Self {
        Self {
            args: Arc::from(args.into_boxed_slice()),
            kwargs: Arc::new(RwLock::new(kwargs)),
        }
    }

    pub fn args(&self) -> PyArgsTuple<V> {
        self.args.clone()
    }

    pub fn kwargs(&self) -> PyArgsProtocolDict<K, V> {
        self.kwargs.clone()
    }

    pub fn args_kwargs(&self) -> (PyArgsTuple<V>, PyArgsProtocolDict<K, V>) {
        (self.args.clone(), self.kwargs.clone())
    }

    pub fn len(&self) -> Result<usize, SourceError> {
        Ok(self.args.len() + self.kwargs.read().map_err(py_args_lock_error)?.len())
    }

    pub fn is_empty(&self) -> Result<bool, SourceError> {
        Ok(self.len()? == 0)
    }

    pub fn items(&self) -> Result<Vec<PyArgsPair<K, V>>, SourceError> {
        Ok(self
            .kwargs
            .read()
            .map_err(py_args_lock_error)?
            .iter()
            .map(|entry| (entry.key.clone(), entry.value.clone()))
            .collect())
    }
}

/// A boxed source dictionary item iterator.
pub type PyArgsDictIter<'a, K, V> =
    Box<dyn Iterator<Item = Result<(Arc<K>, Arc<V>), SourceError>> + 'a>;

/// A boxed source mask iterator.
pub type PyArgsMaskIter<'a, M> = Box<dyn Iterator<Item = Result<M, SourceError>> + 'a>;

/// A narrow fallible dictionary provider for dynamic `PyArgs` adapters.
///
/// The iterator is boxed only at this protocol boundary.  Implementations
/// must acquire and release any source lock around each `next` operation and
/// must not hold it while a caller invokes a callback.
pub trait PyArgsDictProvider<K, V> {
    fn len(&self) -> Result<usize, SourceError>;

    fn is_empty(&self) -> Result<bool, SourceError> {
        Ok(self.len()? == 0)
    }

    fn items(&self) -> Result<PyArgsDictIter<'_, K, V>, SourceError>;
}

/// A narrow fallible mask provider for `filter_with_mask`.
pub trait PyArgsMaskProvider<M> {
    fn len(&self) -> Result<usize, SourceError>;

    fn is_empty(&self) -> Result<bool, SourceError> {
        Ok(self.len()? == 0)
    }

    fn iter(&self) -> Result<PyArgsMaskIter<'_, M>, SourceError>;
}

impl PyArgsMaskProvider<bool> for [bool] {
    fn len(&self) -> Result<usize, SourceError> {
        Ok(<[bool]>::len(self))
    }

    fn iter(&self) -> Result<PyArgsMaskIter<'_, bool>, SourceError> {
        Ok(Box::new(self.iter().copied().map(Ok)))
    }
}

impl PyArgsMaskProvider<bool> for Vec<bool> {
    fn len(&self) -> Result<usize, SourceError> {
        Ok(self.as_slice().len())
    }

    fn iter(&self) -> Result<PyArgsMaskIter<'_, bool>, SourceError> {
        Ok(Box::new(self.as_slice().iter().copied().map(Ok)))
    }
}

impl<const N: usize> PyArgsMaskProvider<bool> for [bool; N] {
    fn len(&self) -> Result<usize, SourceError> {
        Ok(N)
    }

    fn iter(&self) -> Result<PyArgsMaskIter<'_, bool>, SourceError> {
        Ok(Box::new(self.as_slice().iter().copied().map(Ok)))
    }
}

/// A source-shaped `(args, kwargs)` container.
///
/// `kwargs` remains a shared mutable dictionary alias.  All operations read
/// its keys and values through short guards and release the guard before
/// invoking user callbacks or protocols.
#[derive(Clone, Debug)]
pub struct PyArgs<K, V> {
    args: PyArgsTuple<V>,
    kwargs: PyArgsDict<K, V>,
}

impl<K, V> PyArgs<K, V>
where
    K: Eq + Hash,
{
    /// Construct a typed value from owned arguments and an owned keyword map.
    /// Hashing the owned map occurs before the shared lock is installed.
    pub fn new<I>(args: I, kwargs: IndexMap<K, V>) -> Self
    where
        I: IntoIterator<Item = V>,
    {
        let args = Arc::from(
            args.into_iter()
                .map(Arc::new)
                .collect::<Vec<_>>()
                .into_boxed_slice(),
        );
        let kwargs = kwargs
            .into_iter()
            .map(|(key, value)| (Arc::new(key), Arc::new(value)))
            .collect();
        Self {
            args,
            kwargs: Arc::new(RwLock::new(kwargs)),
        }
    }

    /// Construct from the original identity-bearing tuple and dictionary
    /// handles.  No snapshot or conversion is performed.
    pub fn from_shared(args: PyArgsTuple<V>, kwargs: PyArgsDict<K, V>) -> Self {
        Self { args, kwargs }
    }

    /// Validate the tuple input before probing the dictionary input, then
    /// retain both original identity handles without snapshotting either.
    pub fn try_from_shared_providers<A, D>(
        args_provider: A,
        dict_provider: D,
    ) -> Result<Self, SourceError>
    where
        A: FnOnce() -> Result<PyArgsTuple<V>, SourceError>,
        D: FnOnce() -> Result<PyArgsDict<K, V>, SourceError>,
    {
        let args = args_provider()?;
        let kwargs = dict_provider()?;
        Ok(Self::from_shared(args, kwargs))
    }

    /// Return the original tuple/dictionary handles.
    pub fn args_kwargs(&self) -> (PyArgsTuple<V>, PyArgsDict<K, V>) {
        (self.args.clone(), self.kwargs.clone())
    }

    /// Return the original tuple handle.
    pub fn args(&self) -> PyArgsTuple<V> {
        self.args.clone()
    }

    /// Return the original mutable dictionary handle.
    pub fn kwargs(&self) -> PyArgsDict<K, V> {
        self.kwargs.clone()
    }

    /// Return the source container length.
    pub fn len(&self) -> Result<usize, SourceError> {
        let kwargs = self.kwargs.read().map_err(py_args_lock_error)?;
        Ok(self.args.len() + kwargs.len())
    }

    /// Return the source container length through an explicit keyword
    /// provider, preserving the provider's fallible length operation.
    pub fn len_with_dict_provider<P>(&self, provider: &P) -> Result<usize, SourceError>
    where
        P: PyArgsDictProvider<K, V>,
    {
        Ok(self.args.len() + provider.len()?)
    }

    /// Return whether the source container is empty.
    pub fn is_empty(&self) -> Result<bool, SourceError> {
        Ok(self.len()? == 0)
    }

    /// Apply a callback in source order and return fresh containers.
    pub fn map<F>(&self, callback: F) -> Result<Self, SourceError>
    where
        F: FnMut(Arc<V>) -> Result<Arc<V>, SourceError>,
    {
        self.map_with_dict_provider_typed(&SharedPyArgsDict(self.kwargs.clone()), callback)
    }

    /// Apply a callback using an explicit dynamic keyword provider.
    pub fn map_with_dict_provider<P, F>(
        &self,
        provider: &P,
        mut callback: F,
    ) -> Result<PyArgsProtocol<K, V>, SourceError>
    where
        K: HashEqProtocol,
        P: PyArgsDictProvider<K, V>,
        F: FnMut(Arc<V>) -> Result<Arc<V>, SourceError>,
    {
        let mapped_args = self.map_positional(&mut callback)?;
        let mut mapped_kwargs = Vec::new();
        for item in provider.items()? {
            let (key, value) = item?;
            let mapped = callback(value)?;
            insert_protocol_output(&mut mapped_kwargs, key, mapped)?;
        }
        Ok(PyArgsProtocol::from_parts(mapped_args, mapped_kwargs))
    }

    fn map_with_dict_provider_typed<P, F>(
        &self,
        provider: &P,
        mut callback: F,
    ) -> Result<Self, SourceError>
    where
        P: PyArgsDictProvider<K, V>,
        F: FnMut(Arc<V>) -> Result<Arc<V>, SourceError>,
    {
        let mapped_args = self.map_positional_typed(&mut callback)?;
        let mut mapped_kwargs = IndexMap::new();
        for item in provider.items()? {
            let (key, value) = item?;
            let mapped = callback(value)?;
            mapped_kwargs.insert(key, mapped);
        }
        Ok(Self::from_typed_parts(mapped_args, mapped_kwargs))
    }

    fn map_positional<F>(&self, callback: &mut F) -> Result<Vec<Arc<V>>, SourceError>
    where
        F: FnMut(Arc<V>) -> Result<Arc<V>, SourceError>,
    {
        self.args
            .iter()
            .map(|value| callback(value.clone()).map_err(py_args_positional_error))
            .collect()
    }

    fn map_positional_typed<F>(&self, callback: &mut F) -> Result<Vec<Arc<V>>, SourceError>
    where
        F: FnMut(Arc<V>) -> Result<Arc<V>, SourceError>,
    {
        self.args
            .iter()
            .map(|value| callback(value.clone()).map_err(py_args_positional_error))
            .collect()
    }

    /// Map one item from `ys` with every value, consuming no extra item.
    pub fn map2<I, Y, F>(&self, ys: I, callback: F) -> Result<Self, SourceError>
    where
        I: IntoIterator<Item = Y>,
        F: FnMut(Arc<V>, Y) -> Result<Arc<V>, SourceError>,
    {
        self.map2_with_dict_provider_typed(ys, &SharedPyArgsDict(self.kwargs.clone()), callback)
    }

    /// `map2` with an explicit dynamic keyword provider.
    pub fn map2_with_dict_provider<I, Y, P, F>(
        &self,
        ys: I,
        provider: &P,
        mut callback: F,
    ) -> Result<PyArgsProtocol<K, V>, SourceError>
    where
        I: IntoIterator<Item = Y>,
        K: HashEqProtocol,
        P: PyArgsDictProvider<K, V>,
        F: FnMut(Arc<V>, Y) -> Result<Arc<V>, SourceError>,
    {
        let mut values = ys.into_iter();
        let mut mapped_args = Vec::with_capacity(self.args.len());
        for value in self.args.iter() {
            let next = values.next().ok_or_else(py_args_positional_stop)?;
            mapped_args.push(callback(value.clone(), next).map_err(py_args_positional_error)?);
        }
        let mut mapped_kwargs = Vec::new();
        for item in provider.items()? {
            let (key, value) = item?;
            let next = values.next().ok_or_else(py_args_stop)?;
            insert_protocol_output(&mut mapped_kwargs, key, callback(value, next)?)?;
        }
        Ok(PyArgsProtocol::from_parts(mapped_args, mapped_kwargs))
    }

    fn map2_with_dict_provider_typed<I, Y, P, F>(
        &self,
        ys: I,
        provider: &P,
        mut callback: F,
    ) -> Result<Self, SourceError>
    where
        I: IntoIterator<Item = Y>,
        P: PyArgsDictProvider<K, V>,
        F: FnMut(Arc<V>, Y) -> Result<Arc<V>, SourceError>,
    {
        let mut values = ys.into_iter();
        let mut mapped_args = Vec::with_capacity(self.args.len());
        for value in self.args.iter() {
            let next = values.next().ok_or_else(py_args_positional_stop)?;
            mapped_args.push(callback(value.clone(), next).map_err(py_args_positional_error)?);
        }
        let mut mapped_kwargs = IndexMap::new();
        for item in provider.items()? {
            let (key, value) = item?;
            let next = values.next().ok_or_else(py_args_stop)?;
            let mapped = callback(value, next)?;
            mapped_kwargs.insert(key, mapped);
        }
        Ok(Self::from_typed_parts(mapped_args, mapped_kwargs))
    }

    /// Filter values with a provider, using source-order truthiness calls.
    pub fn filter_with_mask<P>(&self, mask: &P) -> Result<Self, SourceError>
    where
        P: PyArgsMaskProvider<bool>,
    {
        self.filter_with_mask_provider(mask, Ok)
    }

    /// Fallible source hash/equality output path for filtered dynamic keys.
    pub fn filter_with_mask_protocol<P>(
        &self,
        mask: &P,
    ) -> Result<PyArgsProtocol<K, V>, SourceError>
    where
        K: HashEqProtocol,
        P: PyArgsMaskProvider<bool>,
    {
        let provider = SharedPyArgsDict(self.kwargs.clone());
        self.filter_with_mask_and_dict_provider_protocol(mask, &provider, Ok)
    }

    /// Filter values with a dynamic mask and fallible truthiness callback.
    pub fn filter_with_mask_provider<M, P, F>(
        &self,
        mask: &P,
        truthy: F,
    ) -> Result<Self, SourceError>
    where
        P: PyArgsMaskProvider<M>,
        F: FnMut(M) -> Result<bool, SourceError>,
    {
        let provider = SharedPyArgsDict(self.kwargs.clone());
        self.filter_with_mask_and_dict_provider_typed(mask, &provider, truthy)
    }

    /// Filter with both explicit dynamic mask and dictionary providers.
    pub fn filter_with_mask_and_dict_provider<M, P, D, F>(
        &self,
        mask: &P,
        provider: &D,
        mut truthy: F,
    ) -> Result<PyArgsProtocol<K, V>, SourceError>
    where
        K: HashEqProtocol,
        P: PyArgsMaskProvider<M>,
        D: PyArgsDictProvider<K, V>,
        F: FnMut(M) -> Result<bool, SourceError>,
    {
        let mask_len = mask.len()?;
        let self_len = self.len_with_dict_provider(provider)?;
        if mask_len != self_len {
            return Err(py_args_assertion());
        }
        let mut keeps = mask.iter()?;
        let mut kept_args = Vec::new();
        for value in self.args.iter() {
            let mask_value = keeps
                .next()
                .ok_or_else(py_args_positional_stop)?
                .map_err(py_args_positional_error)?;
            let keep = truthy(mask_value).map_err(py_args_positional_error)?;
            if keep {
                kept_args.push(value.clone());
            }
        }
        let mut kept_kwargs = Vec::new();
        for item in provider.items()? {
            let (key, value) = item?;
            let keep = truthy(keeps.next().ok_or_else(py_args_stop)??)?;
            if keep {
                insert_protocol_output(&mut kept_kwargs, key, value)?;
            }
        }
        Ok(PyArgsProtocol::from_parts(kept_args, kept_kwargs))
    }

    fn filter_with_mask_and_dict_provider_typed<M, P, D, F>(
        &self,
        mask: &P,
        provider: &D,
        mut truthy: F,
    ) -> Result<Self, SourceError>
    where
        P: PyArgsMaskProvider<M>,
        D: PyArgsDictProvider<K, V>,
        F: FnMut(M) -> Result<bool, SourceError>,
    {
        let mask_len = mask.len()?;
        let self_len = self.len_with_dict_provider(provider)?;
        if mask_len != self_len {
            return Err(py_args_assertion());
        }
        let mut keeps = mask.iter()?;
        let mut kept_args = Vec::new();
        for value in self.args.iter() {
            let mask_value = keeps
                .next()
                .ok_or_else(py_args_positional_stop)?
                .map_err(py_args_positional_error)?;
            let keep = truthy(mask_value).map_err(py_args_positional_error)?;
            if keep {
                kept_args.push(value.clone());
            }
        }
        let mut kept_kwargs = IndexMap::new();
        for item in provider.items()? {
            let (key, value) = item?;
            let keep = truthy(keeps.next().ok_or_else(py_args_stop)??)?;
            if keep {
                kept_kwargs.insert(key, value);
            }
        }
        Ok(Self::from_typed_parts(kept_args, kept_kwargs))
    }

    /// Filter with dynamic providers and fallible output key protocols.
    pub fn filter_with_mask_and_dict_provider_protocol<M, P, D, F>(
        &self,
        mask: &P,
        provider: &D,
        mut truthy: F,
    ) -> Result<PyArgsProtocol<K, V>, SourceError>
    where
        K: HashEqProtocol,
        P: PyArgsMaskProvider<M>,
        D: PyArgsDictProvider<K, V>,
        F: FnMut(M) -> Result<bool, SourceError>,
    {
        let mask_len = mask.len()?;
        let self_len = self.len_with_dict_provider(provider)?;
        if mask_len != self_len {
            return Err(py_args_assertion());
        }
        let mut keeps = mask.iter()?;
        let mut kept_args = Vec::new();
        for value in self.args.iter() {
            let mask_value = keeps
                .next()
                .ok_or_else(py_args_positional_stop)?
                .map_err(py_args_positional_error)?;
            if truthy(mask_value).map_err(py_args_positional_error)? {
                kept_args.push(value.clone());
            }
        }
        let mut kept_kwargs = Vec::new();
        for item in provider.items()? {
            let (key, value) = item?;
            if truthy(keeps.next().ok_or_else(py_args_stop)??)? {
                insert_protocol_output(&mut kept_kwargs, key, value)?;
            }
        }
        Ok(PyArgsProtocol::from_parts(kept_args, kept_kwargs))
    }

    /// Fallible source hash/equality output path for dynamic keys.
    pub fn map_protocol<F>(&self, callback: F) -> Result<PyArgsProtocol<K, V>, SourceError>
    where
        K: HashEqProtocol,
        F: FnMut(Arc<V>) -> Result<Arc<V>, SourceError>,
    {
        self.map_protocol_with_dict_provider(&SharedPyArgsDict(self.kwargs.clone()), callback)
    }

    /// Fallible source hash/equality output path with an explicit provider.
    pub fn map_protocol_with_dict_provider<P, F>(
        &self,
        provider: &P,
        mut callback: F,
    ) -> Result<PyArgsProtocol<K, V>, SourceError>
    where
        K: HashEqProtocol,
        P: PyArgsDictProvider<K, V>,
        F: FnMut(Arc<V>) -> Result<Arc<V>, SourceError>,
    {
        let mapped_args = self.map_positional(&mut callback)?;
        let mut mapped_kwargs = Vec::new();
        for item in provider.items()? {
            let (key, value) = item?;
            let mapped = callback(value)?;
            insert_protocol_output(&mut mapped_kwargs, key, mapped)?;
        }
        Ok(PyArgsProtocol::from_parts(mapped_args, mapped_kwargs))
    }

    fn from_typed_parts(args: Vec<Arc<V>>, kwargs: IndexMap<Arc<K>, Arc<V>>) -> Self {
        Self {
            args: Arc::from(args.into_boxed_slice()),
            kwargs: Arc::new(RwLock::new(kwargs)),
        }
    }
}

fn insert_protocol_output<K, V>(
    output: &mut Vec<PyArgsProtocolEntry<K, V>>,
    key: Arc<K>,
    value: Arc<V>,
) -> Result<(), SourceError>
where
    K: HashEqProtocol,
{
    let hash = key.source_hash()?;
    for existing in output.iter_mut() {
        if existing.source_hash == hash
            && (Arc::ptr_eq(&existing.key, &key) || existing.key.source_eq(&key)?)
        {
            existing.value = value;
            return Ok(());
        }
    }
    output.push(PyArgsProtocolEntry {
        key,
        value,
        source_hash: hash,
    });
    Ok(())
}

/// Function form shared by the `py_args_map!` facade.
pub fn py_args_map<K, V, F>(args: &PyArgs<K, V>, callback: F) -> Result<PyArgs<K, V>, SourceError>
where
    K: Eq + Hash,
    F: FnMut(Arc<V>) -> Result<Arc<V>, SourceError>,
{
    args.map(callback)
}

/// Function form shared by the `py_args_map2!` facade.
pub fn py_args_map2<K, V, I, Y, F>(
    args: &PyArgs<K, V>,
    ys: I,
    callback: F,
) -> Result<PyArgs<K, V>, SourceError>
where
    K: Eq + Hash,
    I: IntoIterator<Item = Y>,
    F: FnMut(Arc<V>, Y) -> Result<Arc<V>, SourceError>,
{
    args.map2(ys, callback)
}

/// Function form shared by the `py_args_filter_with_mask!` facade.
pub fn py_args_filter_with_mask<K, V, P>(
    args: &PyArgs<K, V>,
    mask: &P,
) -> Result<PyArgs<K, V>, SourceError>
where
    K: Eq + Hash,
    P: PyArgsMaskProvider<bool>,
{
    args.filter_with_mask(mask)
}

struct SharedPyArgsDict<K, V>(PyArgsDict<K, V>);

impl<K, V> PyArgsDictProvider<K, V> for SharedPyArgsDict<K, V>
where
    K: Eq + Hash,
{
    fn len(&self) -> Result<usize, SourceError> {
        Ok(self.0.read().map_err(py_args_lock_error)?.len())
    }

    fn items(&self) -> Result<PyArgsDictIter<'_, K, V>, SourceError> {
        Ok(Box::new(SharedPyArgsItems {
            map: self.0.clone(),
            keys: None,
            index: 0,
        }))
    }
}

struct SharedPyArgsItems<K, V> {
    map: PyArgsDict<K, V>,
    keys: Option<Vec<Arc<K>>>,
    index: usize,
}

impl<K, V> Iterator for SharedPyArgsItems<K, V>
where
    K: Eq + Hash,
{
    type Item = Result<(Arc<K>, Arc<V>), SourceError>;

    fn next(&mut self) -> Option<Self::Item> {
        let map = match self.map.read() {
            Ok(map) => map,
            Err(_) => return Some(Err(py_args_lock_error(()))),
        };
        let current: Vec<Arc<K>> = map.keys().cloned().collect();
        if let Some(expected) = &self.keys {
            if expected.len() != current.len()
                || expected
                    .iter()
                    .zip(&current)
                    .any(|(left, right)| !Arc::ptr_eq(left, right))
            {
                return Some(Err(py_args_mutation_error()));
            }
        } else {
            self.keys = Some(current);
        }
        let index = self.index;
        let key = self.keys.as_ref()?.get(index)?.clone();
        let (_, value) = map.get_index(index)?;
        self.index += 1;
        Some(Ok((key, value.clone())))
    }
}

fn py_args_assertion() -> SourceError {
    SourceError::new(crate::_src::core::SourceErrorClass::AssertionError, "")
}

fn py_args_stop() -> SourceError {
    SourceError::new(crate::_src::core::SourceErrorClass::StopIteration, "")
}

fn py_args_positional_stop() -> SourceError {
    py_args_positional_error(py_args_stop())
}

fn py_args_positional_error(error: SourceError) -> SourceError {
    if error.class != crate::_src::core::SourceErrorClass::StopIteration {
        return error;
    }
    let cause = error;
    SourceError::with_cause(
        crate::_src::core::SourceErrorClass::RuntimeError,
        "generator raised StopIteration",
        cause,
    )
}

fn py_args_lock_error<E>(_error: E) -> SourceError {
    SourceError::new(
        crate::_src::core::SourceErrorClass::RuntimeError,
        "PyArgs dictionary lock poisoned",
    )
}

fn py_args_mutation_error() -> SourceError {
    SourceError::new(
        crate::_src::core::SourceErrorClass::RuntimeError,
        "dictionary changed size during iteration",
    )
}

/// Eagerly consume an iterable using source-style fallible hash/equality.
///
/// This is the dynamic equivalent of `dict.fromkeys(it).keys()`: iterator
/// failures and protocol failures are propagated, and the first object is
/// retained for each unique key.  The fallible iterator form is separate from
/// [`stable_unique`] so the static adapter keeps its existing signature.
pub fn stable_unique_fallible<I, T>(items: I) -> Result<Vec<T>, SourceError>
where
    I: IntoIterator<Item = Result<T, SourceError>>,
    T: HashEqProtocol,
{
    let mut unique = Vec::new();
    for item in items {
        let item = item?;
        let (present, hash) = probe_protocol(&unique, &item)?;
        if !present {
            unique.push(ProtocolEntry { value: item, hash });
        }
    }
    Ok(unique.into_iter().map(|entry| entry.value).collect())
}

/// Eager fallible-protocol variant for an infallible Rust iterator.
pub fn stable_unique_protocol<I, T>(items: I) -> Result<Vec<T>, SourceError>
where
    I: IntoIterator<Item = T>,
    T: HashEqProtocol,
{
    stable_unique_fallible(items.into_iter().map(Ok))
}

struct ProtocolEntry<T> {
    value: T,
    hash: u64,
}

fn probe_protocol<T>(values: &[ProtocolEntry<T>], candidate: &T) -> Result<(bool, u64), SourceError>
where
    T: HashEqProtocol,
{
    let candidate_hash = candidate.source_hash()?;
    for value in values {
        if value.hash != candidate_hash {
            continue;
        }
        if value.value.source_identity(candidate) || value.value.source_eq(candidate)? {
            return Ok((true, candidate_hash));
        }
    }
    Ok((false, candidate_hash))
}

fn probe_protocol_indices<T>(
    values: &[ProtocolEntry<T>],
    indices: &[usize],
    candidate: &T,
) -> Result<(bool, u64), SourceError>
where
    T: HashEqProtocol,
{
    let candidate_hash = candidate.source_hash()?;
    for &index in indices {
        let value = &values[index];
        if value.hash != candidate_hash {
            continue;
        }
        if value.value.source_identity(candidate) || value.value.source_eq(candidate)? {
            return Ok((true, candidate_hash));
        }
    }
    Ok((false, candidate_hash))
}

/// An insertion-ordered set backed by a hash set for membership checks.
///
/// As in the source `OrderedSet`, iteration follows first-insertion order and
/// repeated values do not add another entry.  The Rust representation is
/// homogeneous and requires infallible `Hash`/`Eq`; it does not invent a
/// dynamic Python object or callback-error model.
pub struct OrderedSet<T> {
    elts_set: HashSet<T>,
    elts_list: Vec<T>,
}

impl<T> OrderedSet<T>
where
    T: Eq + Hash + Clone,
{
    /// Construct an empty ordered set.
    pub fn new() -> Self {
        Self {
            elts_set: HashSet::new(),
            elts_list: Vec::new(),
        }
    }

    /// Add one value if it has not already been observed.
    pub fn add(&mut self, elt: T) {
        if self.elts_set.insert(elt.clone()) {
            // Keep the insertion order in a separate owned vector.  The
            // source stores the same object reference in both containers;
            // cloning is the explicit Rust value / aliasing adaptation.
            self.elts_list.push(elt);
        }
    }

    /// Add each item in encounter order.
    pub fn update<I>(&mut self, elts: I)
    where
        I: IntoIterator<Item = T>,
    {
        for elt in elts {
            self.add(elt);
        }
    }

    /// Iterate over values in first-insertion order.
    pub fn iter(&self) -> impl Iterator<Item = &T> {
        self.elts_list.iter()
    }

    /// Return the number of unique values.
    pub fn len(&self) -> usize {
        self.elts_list.len()
    }

    /// Return whether no values have been inserted.
    pub fn is_empty(&self) -> bool {
        self.elts_list.is_empty()
    }

    /// Test membership using the source set semantics.
    pub fn contains(&self, elt: &T) -> bool {
        self.elts_set.contains(elt)
    }
}

/// An insertion-ordered set backed by source fallible hash/equality methods.
///
/// The ordered vector is the sole owner of each value.  This preserves the
/// source object's identity and avoids cloning an object into separate set and
/// list containers.  A value is appended only after membership's hash and
/// equality probes have succeeded, matching `OrderedSet.add` when a callback
/// raises.
pub struct OrderedSetProtocol<T> {
    // Values are owned once.  The source set and ordered list both retain
    // references to the same objects, so indices preserve that aliasing while
    // still allowing the two containers to diverge in the stateful-protocol
    // case where the second set.add probe finds an equal value.
    entries: Vec<ProtocolEntry<T>>,
    membership: Vec<usize>,
    elts_list: Vec<usize>,
}

/// Alias emphasizing that this is the fallible/dynamic variant.
pub type FallibleOrderedSet<T> = OrderedSetProtocol<T>;

impl<T> OrderedSetProtocol<T>
where
    T: HashEqProtocol,
{
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
            membership: Vec::new(),
            elts_list: Vec::new(),
        }
    }

    pub fn add(&mut self, elt: T) -> Result<(), SourceError> {
        let (present, _) = probe_protocol_indices(&self.entries, &self.membership, &elt)?;
        if !present {
            // The source implementation tests membership and then calls
            // `set.add` separately.  This is a complete second probe, not
            // merely another hash: equality may run again and may fail.
            // Nothing is mutated until that probe succeeds.
            let (already_present, hash) =
                probe_protocol_indices(&self.entries, &self.membership, &elt)?;
            let index = self.entries.len();
            self.entries.push(ProtocolEntry { value: elt, hash });
            if !already_present {
                self.membership.push(index);
            }
            // This append is unconditional after the first probe's false
            // branch, matching OrderedSet.add even when the second set.add
            // probe found an equal value.
            self.elts_list.push(index);
        }
        Ok(())
    }

    pub fn update<I>(&mut self, elts: I) -> Result<(), SourceError>
    where
        I: IntoIterator<Item = Result<T, SourceError>>,
    {
        for elt in elts {
            self.add(elt?)?;
        }
        Ok(())
    }

    pub fn update_values<I>(&mut self, elts: I) -> Result<(), SourceError>
    where
        I: IntoIterator<Item = T>,
    {
        self.update(elts.into_iter().map(Ok))
    }

    pub fn iter(&self) -> impl Iterator<Item = &T> {
        self.elts_list
            .iter()
            .map(|&index| &self.entries[index].value)
    }

    pub fn len(&self) -> usize {
        self.elts_list.len()
    }

    pub fn is_empty(&self) -> bool {
        self.elts_list.is_empty()
    }

    pub fn contains(&self, elt: &T) -> Result<bool, SourceError> {
        Ok(probe_protocol_indices(&self.entries, &self.membership, elt)?.0)
    }
}

impl<T> Default for OrderedSetProtocol<T>
where
    T: HashEqProtocol,
{
    fn default() -> Self {
        Self::new()
    }
}

impl<T> Default for OrderedSet<T>
where
    T: Eq + Hash + Clone,
{
    fn default() -> Self {
        Self::new()
    }
}

/// Substitute values into a cloned sequence, in replacement-iterator order.
pub fn subvals<N, T, I>(list: &[T], replacements: I) -> Result<Vec<T>, UtilError>
where
    I: IntoIterator<Item = (N, T)>,
    N: PyIndex,
    T: Clone,
{
    let mut output = list.to_vec();
    for (index, value) in replacements {
        let index = sequence_index(&index, output.len()).map_err(|failure| match failure {
            IndexFailure::Overflow => UtilError::index_overflow(),
            IndexFailure::OutOfRange => UtilError::assignment_index(),
        })?;
        output[index] = value;
    }
    Ok(output)
}

/// Split a sequence using Python's `args[:n]` and `args[n:]` slice rules.
pub fn split_list<N, T>(args: &[T], sizes: &[N]) -> Vec<Vec<T>>
where
    N: PyIndex,
    T: Clone,
{
    let mut remaining = args.to_vec();
    let mut output = Vec::with_capacity(sizes.len() + 1);
    for size in sizes {
        let end = slice_endpoint(size, remaining.len());
        output.push(remaining[..end].to_vec());
        remaining = remaining[end..].to_vec();
    }
    output.push(remaining);
    output
}

/// Split a sequence and assert that all non-negative sizes consume it exactly.
pub fn split_list_checked<N, T>(args: &[T], sizes: &[N]) -> Result<Vec<Vec<T>>, UtilError>
where
    N: PyIndex,
    T: Clone,
{
    let mut total = BigInt::from(0_u8);
    for size in sizes {
        let size = size.to_bigint();
        if size.sign() == Sign::Minus {
            return Err(UtilError::assertion());
        }
        total += size;
    }
    if total != BigInt::from(args.len()) {
        return Err(UtilError::assertion());
    }
    let mut lists = split_list(args, sizes);
    // Unlike `split_list`, the checked source helper returns only the
    // requested partitions after proving that no remainder exists.
    lists.pop();
    Ok(lists)
}

/// Partition a sequence into false and true elements according to a mask.
pub fn partition_list<T>(mask: &[bool], list: &[T]) -> Result<(Vec<T>, Vec<T>), UtilError>
where
    T: Clone,
{
    if mask.len() != list.len() {
        return Err(UtilError::assertion());
    }
    let mut false_values = Vec::new();
    let mut true_values = Vec::new();
    for (&is_true, value) in mask.iter().zip(list) {
        if is_true {
            true_values.push(value.clone());
        } else {
            false_values.push(value.clone());
        }
    }
    Ok((false_values, true_values))
}

/// A statically typed equivalent of a Python union-valued merged list item.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum MergeValue<T0, T1> {
    /// Value consumed from the false branch (`l0`).
    False(T0),
    /// Value consumed from the true branch (`l1`).
    True(T1),
}

/// Merge two sequences according to a boolean mask.
pub fn merge_lists<T0, T1>(
    mask: &[bool],
    false_values: &[T0],
    true_values: &[T1],
) -> Result<Vec<MergeValue<T0, T1>>, UtilError>
where
    T0: Clone,
    T1: Clone,
{
    let true_count = mask.iter().filter(|&&value| value).count();
    let false_count = mask.len() - true_count;
    if true_count != true_values.len() || false_count != false_values.len() {
        return Err(UtilError::assertion());
    }
    let mut false_iter = false_values.iter();
    let mut true_iter = true_values.iter();
    let mut output = Vec::with_capacity(mask.len());
    for &is_true in mask {
        if is_true {
            output.push(MergeValue::True(
                true_iter.next().expect("mask count was checked").clone(),
            ));
        } else {
            output.push(MergeValue::False(
                false_iter.next().expect("mask count was checked").clone(),
            ));
        }
    }
    Ok(output)
}

/// Substitute source values, consuming one base value for each `None`.
pub fn subs_list<I, T>(
    substitutions: &[Option<I>],
    source: &[T],
    base: impl IntoIterator<Item = T>,
) -> Result<Vec<T>, UtilError>
where
    I: PyIndex,
    T: Clone,
{
    let mut base = base.into_iter();
    let mut output = Vec::with_capacity(substitutions.len());
    for substitution in substitutions {
        match substitution {
            Some(index) => {
                let index =
                    sequence_index(index, source.len()).map_err(|failure| match failure {
                        IndexFailure::Overflow => UtilError::index_overflow(),
                        IndexFailure::OutOfRange => UtilError::index(),
                    })?;
                output.push(source[index].clone());
            }
            None => output.push(base.next().ok_or_else(UtilError::stop_iteration)?),
        }
    }
    if base.next().is_some() {
        return Err(UtilError::assertion());
    }
    Ok(output)
}

/// Substitute from either of two source sequences, then consume base values.
pub fn subs_list2<I1, I2, T>(
    substitutions1: &[Option<I1>],
    substitutions2: &[Option<I2>],
    source1: &[T],
    source2: &[T],
    base: impl IntoIterator<Item = T>,
) -> Result<Vec<T>, UtilError>
where
    I1: PyIndex,
    I2: PyIndex,
    T: Clone,
{
    if substitutions1.len() != substitutions2.len() {
        return Err(UtilError::assertion());
    }
    let mut base = base.into_iter();
    let mut output = Vec::with_capacity(substitutions1.len());
    for (substitution1, substitution2) in substitutions1.iter().zip(substitutions2) {
        if let Some(index) = substitution1 {
            let index = sequence_index(index, source1.len()).map_err(|failure| match failure {
                IndexFailure::Overflow => UtilError::index_overflow(),
                IndexFailure::OutOfRange => UtilError::index(),
            })?;
            output.push(source1[index].clone());
        } else if let Some(index) = substitution2 {
            let index = sequence_index(index, source2.len()).map_err(|failure| match failure {
                IndexFailure::Overflow => UtilError::index_overflow(),
                IndexFailure::OutOfRange => UtilError::index(),
            })?;
            output.push(source2[index].clone());
        } else {
            output.push(base.next().ok_or_else(UtilError::stop_iteration)?);
        }
    }
    if base.next().is_some() {
        return Err(UtilError::assertion());
    }
    Ok(output)
}

/// Concatenate nested iterables in encounter order.
pub fn concatenate<I, J, T>(sequences: I) -> Vec<T>
where
    I: IntoIterator<Item = J>,
    J: IntoIterator<Item = T>,
{
    sequences
        .into_iter()
        .flat_map(IntoIterator::into_iter)
        .collect()
}

/// Alias of [`concatenate`], matching the source `flatten = concatenate`.
pub use concatenate as flatten;

/// Split an iterator into subsequences of the requested lengths.
pub fn unflatten<N, I, T>(values: I, lengths: &[N]) -> Result<Vec<Vec<T>>, UtilError>
where
    N: PyIndex,
    I: IntoIterator<Item = T>,
{
    let mut values = values.into_iter();
    let mut output = Vec::with_capacity(lengths.len());
    for length in lengths {
        let mut remaining = length.to_bigint();
        let mut group = Vec::new();
        while remaining.sign() != Sign::Minus && remaining != BigInt::from(0_u8) {
            group.push(values.next().ok_or_else(UtilError::stop_iteration)?);
            remaining -= 1_u8;
        }
        output.push(group);
    }
    if values.next().is_some() {
        return Err(UtilError::assertion());
    }
    Ok(output)
}

/// Insert a value at a non-negative tuple position.
pub fn tuple_insert<N, T>(tuple: &[T], index: N, value: T) -> Result<Vec<T>, UtilError>
where
    N: PyIndex,
    T: Clone,
{
    let index_repr = index.source_repr();
    let index = index.to_bigint();
    let length = BigInt::from(tuple.len());
    if index.sign() == Sign::Minus || index > length {
        return Err(UtilError::tuple_assertion(&index_repr, tuple.len()));
    }
    let index = usize::try_from(&index).expect("validated tuple insertion index fits usize");
    let mut output = Vec::with_capacity(tuple.len() + 1);
    output.extend_from_slice(&tuple[..index]);
    output.push(value);
    output.extend_from_slice(&tuple[index..]);
    Ok(output)
}

/// Delete a value at a non-negative tuple position.
pub fn tuple_delete<N, T>(tuple: &[T], index: N) -> Result<Vec<T>, UtilError>
where
    N: PyIndex,
    T: Clone,
{
    let index_repr = index.source_repr();
    let index = index.to_bigint();
    let length = BigInt::from(tuple.len());
    if index.sign() == Sign::Minus || index >= length {
        return Err(UtilError::tuple_assertion(&index_repr, tuple.len()));
    }
    let index = usize::try_from(&index).expect("validated tuple deletion index fits usize");
    let mut output = Vec::with_capacity(tuple.len() - 1);
    output.extend_from_slice(&tuple[..index]);
    output.extend_from_slice(&tuple[index + 1..]);
    Ok(output)
}

/// Replace a value at a non-negative tuple position.
pub fn tuple_update<N, T>(tuple: &[T], index: N, value: T) -> Result<Vec<T>, UtilError>
where
    N: PyIndex,
    T: Clone,
{
    let index_repr = index.source_repr();
    let index = index.to_bigint();
    let length = BigInt::from(tuple.len());
    if index.sign() == Sign::Minus || index >= length {
        return Err(UtilError::tuple_assertion(&index_repr, tuple.len()));
    }
    let index = usize::try_from(&index).expect("validated tuple update index fits usize");
    let mut output = tuple.to_vec();
    output[index] = value;
    Ok(output)
}

/// Return the mathematical ceiling of `x / y` without floating-point loss.
pub fn ceil_of_ratio<X, Y>(x: X, y: Y) -> Result<BigInt, UtilError>
where
    X: PyIndex,
    Y: PyIndex,
{
    let x = x.to_bigint();
    let y = y.to_bigint();
    if y == BigInt::from(0_u8) {
        return Err(UtilError::zero_division());
    }
    let mut quotient = &x / &y;
    if &x % &y != BigInt::from(0_u8) && x.sign() == y.sign() {
        quotient += 1_u8;
    }
    Ok(quotient)
}

/// Node adapter for [`toposort`], mirroring `jaxlib_utils.topological_sort(..., "parents")`.
pub trait ToposortNode: Clone {
    type Id: Eq + Hash;

    fn toposort_id(&self) -> Self::Id;
    fn toposort_parents(&self) -> Vec<Self>;
}

/// Topologically sort reachable nodes from `end_nodes` in exact `jaxlib` order.
pub fn toposort<N: ToposortNode>(end_nodes_iterable: impl IntoIterator<Item = N>) -> Vec<N> {
    let mut end_nodes = Vec::new();
    let mut seen = HashSet::new();
    for node in end_nodes_iterable {
        if seen.insert(node.toposort_id()) {
            end_nodes.push(node);
        }
    }

    let mut sorted_nodes = Vec::new();
    if end_nodes.is_empty() {
        return sorted_nodes;
    }

    let mut stack = end_nodes.clone();
    let mut child_counts: HashMap<N::Id, usize> = HashMap::new();
    while let Some(node) = stack.pop() {
        let id = node.toposort_id();
        let count = child_counts.entry(id).or_insert(0);
        if *count == 0 {
            for parent in node.toposort_parents() {
                stack.push(parent);
            }
        }
        *child_counts
            .get_mut(&node.toposort_id())
            .expect("node inserted into child_counts") += 1;
    }

    for node in &end_nodes {
        if let Some(count) = child_counts.get_mut(&node.toposort_id()) {
            *count -= 1;
        }
    }

    let mut childless_nodes = Vec::with_capacity(end_nodes.len());
    for node in &end_nodes {
        if child_counts[&node.toposort_id()] == 0 {
            childless_nodes.push(node.clone());
        }
    }

    while let Some(node) = childless_nodes.pop() {
        let parents = node.toposort_parents();
        sorted_nodes.push(node);
        for parent in parents {
            let count = child_counts
                .get_mut(&parent.toposort_id())
                .expect("parent visited during counting");
            if *count == 1 {
                childless_nodes.push(parent);
            } else {
                *count -= 1;
            }
        }
    }

    sorted_nodes.reverse();
    sorted_nodes
}
