// Copyright 2022 The JAX Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Event instrumentation callbacks.
//!
//! The Python implementation stores four independent live lists.  A record
//! operation keeps the list object that was current when recording started,
//! then reads one element at a time without retaining a lock while invoking a
//! callback.  Registration and removal therefore remain re-entrant, and a
//! clear replaces the current list without changing an in-flight iteration.

use std::fmt;
use std::sync::{Arc, Mutex, OnceLock};

pub use num_bigint::BigInt;

/// Arbitrary-precision integer used by monitoring metadata and scalars.
pub type Integer = BigInt;

/// A metadata value accepted by the monitoring API.
///
/// Python-compatible arbitrary-precision integer metadata.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Metadata {
    /// A string metadata value.
    Str(String),
    /// An arbitrary-precision integer metadata value.
    Int(BigInt),
}

impl From<String> for Metadata {
    fn from(value: String) -> Self {
        Self::Str(value)
    }
}

impl From<&str> for Metadata {
    fn from(value: &str) -> Self {
        Self::Str(value.to_owned())
    }
}

impl From<bool> for Metadata {
    fn from(value: bool) -> Self {
        Self::Int(BigInt::from(value as u8))
    }
}

macro_rules! impl_metadata_integer {
    ($($type:ty),+ $(,)?) => {
        $(
            impl From<$type> for Metadata {
                fn from(value: $type) -> Self {
                    Self::Int(BigInt::from(value))
                }
            }
        )+
    };
}

impl_metadata_integer!(
    i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
);

impl From<BigInt> for Metadata {
    fn from(value: BigInt) -> Self {
        Self::Int(value)
    }
}

impl From<&BigInt> for Metadata {
    fn from(value: &BigInt) -> Self {
        Self::Int(value.clone())
    }
}

/// An ordered metadata key/value pair.
pub type MetadataEntry = (String, Metadata);

/// A scalar value accepted by [`record_scalar`].
#[derive(Clone, Debug, PartialEq)]
pub enum ScalarValue {
    /// A floating-point scalar.
    Float(f64),
    /// An arbitrary-precision integer scalar.
    Int(BigInt),
}

impl From<f64> for ScalarValue {
    fn from(value: f64) -> Self {
        Self::Float(value)
    }
}

impl From<f32> for ScalarValue {
    fn from(value: f32) -> Self {
        Self::Float(value as f64)
    }
}

impl From<bool> for ScalarValue {
    fn from(value: bool) -> Self {
        Self::Int(BigInt::from(value as u8))
    }
}

macro_rules! impl_scalar_integer {
    ($($type:ty),+ $(,)?) => {
        $(
            impl From<$type> for ScalarValue {
                fn from(value: $type) -> Self {
                    Self::Int(BigInt::from(value))
                }
            }
        )+
    };
}

impl_scalar_integer!(
    i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
);

impl From<BigInt> for ScalarValue {
    fn from(value: BigInt) -> Self {
        Self::Int(value)
    }
}

impl From<&BigInt> for ScalarValue {
    fn from(value: &BigInt) -> Self {
        Self::Int(value.clone())
    }
}

/// Callback invoked by [`record_event`].
pub type EventListener = Arc<dyn Fn(&str, &[MetadataEntry]) + Send + Sync + 'static>;

/// Upstream-compatible descriptive alias for [`EventListener`].
pub type EventListenerWithMetadata = EventListener;

/// Callback invoked by [`record_event_duration_secs`].
pub type EventDurationListener = Arc<dyn Fn(&str, f64, &[MetadataEntry]) + Send + Sync + 'static>;

/// Upstream-compatible descriptive alias for [`EventDurationListener`].
pub type EventDurationListenerWithMetadata = EventDurationListener;

/// Callback invoked by [`record_event_time_span`].
pub type EventTimeSpanListener =
    Arc<dyn Fn(&str, f64, f64, &[MetadataEntry]) + Send + Sync + 'static>;

/// Upstream-compatible descriptive alias for [`EventTimeSpanListener`].
pub type EventTimeSpanListenerWithMetadata = EventTimeSpanListener;

/// Callback invoked by [`record_scalar`].
pub type ScalarListener = Arc<dyn Fn(&str, ScalarValue, &[MetadataEntry]) + Send + Sync + 'static>;

/// Upstream-compatible descriptive alias for [`ScalarListener`].
pub type ScalarListenerWithMetadata = ScalarListener;

/// Error returned when an unregister operation cannot find its callback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnregisterError {
    /// The callback is not present in the current listener list.
    NotRegistered,
}

impl fmt::Display for UnregisterError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotRegistered => formatter.write_str("listener callback is not registered"),
        }
    }
}

impl std::error::Error for UnregisterError {}

type ListenerList<T> = Arc<Mutex<Vec<T>>>;
type ListenerSlot<T> = Mutex<ListenerList<T>>;

static EVENT_LISTENERS: OnceLock<ListenerSlot<EventListener>> = OnceLock::new();
static EVENT_DURATION_LISTENERS: OnceLock<ListenerSlot<EventDurationListener>> = OnceLock::new();
static EVENT_TIME_SPAN_LISTENERS: OnceLock<ListenerSlot<EventTimeSpanListener>> = OnceLock::new();
static SCALAR_LISTENERS: OnceLock<ListenerSlot<ScalarListener>> = OnceLock::new();

fn new_list<T>() -> ListenerList<T> {
    Arc::new(Mutex::new(Vec::new()))
}

fn event_listeners() -> &'static ListenerSlot<EventListener> {
    EVENT_LISTENERS.get_or_init(|| Mutex::new(new_list()))
}

fn event_duration_listeners() -> &'static ListenerSlot<EventDurationListener> {
    EVENT_DURATION_LISTENERS.get_or_init(|| Mutex::new(new_list()))
}

fn event_time_span_listeners() -> &'static ListenerSlot<EventTimeSpanListener> {
    EVENT_TIME_SPAN_LISTENERS.get_or_init(|| Mutex::new(new_list()))
}

fn scalar_listeners() -> &'static ListenerSlot<ScalarListener> {
    SCALAR_LISTENERS.get_or_init(|| Mutex::new(new_list()))
}

fn current<T>(slot: &'static ListenerSlot<T>) -> ListenerList<T> {
    slot.lock()
        .expect("monitoring listener slot poisoned")
        .clone()
}

fn replace<T>(slot: &'static ListenerSlot<T>) {
    *slot.lock().expect("monitoring listener slot poisoned") = new_list();
}

fn append<T>(slot: &'static ListenerSlot<T>, callback: T) {
    // Keep the slot selected while mutating its list.  Otherwise a concurrent
    // clear can replace the slot after `current` returns and lose this update.
    let slot_guard = slot.lock().expect("monitoring listener slot poisoned");
    let list = Arc::clone(&slot_guard);
    list.lock()
        .expect("monitoring listener list poisoned")
        .push(callback);
}

fn remove_first<T>(
    slot: &'static ListenerSlot<T>,
    callback: &T,
    same: impl Fn(&T, &T) -> bool,
) -> Result<(), UnregisterError> {
    // Selection and mutation are one linearizable operation with respect to
    // clear.  Do not hold either lock while invoking callbacks (iteration
    // takes a separate, short-lived list lock for each callback).
    let slot_guard = slot.lock().expect("monitoring listener slot poisoned");
    let list = Arc::clone(&slot_guard);
    let mut listeners = list.lock().expect("monitoring listener list poisoned");
    if let Some(index) = listeners
        .iter()
        .position(|registered| same(registered, callback))
    {
        listeners.remove(index);
        Ok(())
    } else {
        Err(UnregisterError::NotRegistered)
    }
}

fn clone_list<T: Clone>(slot: &'static ListenerSlot<T>) -> Vec<T> {
    let slot_guard = slot.lock().expect("monitoring listener slot poisoned");
    slot_guard
        .lock()
        .expect("monitoring listener list poisoned")
        .clone()
}

fn invoke<T: Clone>(list: ListenerList<T>, mut call: impl FnMut(&T)) {
    let mut index = 0;
    loop {
        let callback = {
            list.lock()
                .expect("monitoring listener list poisoned")
                .get(index)
                .cloned()
        };
        let Some(callback) = callback else { break };
        call(&callback);
        index += 1;
    }
}

/// Record an event without metadata.
pub fn record_event(event: impl Into<String>) {
    record_event_with_metadata(event, Vec::new());
}

/// Record an event with ordered string/integer metadata.
pub fn record_event_with_metadata(
    event: impl Into<String>,
    metadata: impl IntoIterator<Item = MetadataEntry>,
) {
    let event = event.into();
    let metadata: Vec<_> = metadata.into_iter().collect();
    invoke(current(event_listeners()), |callback| {
        callback(&event, &metadata)
    });
}

/// Record an event duration in seconds without metadata.
pub fn record_event_duration_secs(event: impl Into<String>, duration: f64) {
    record_event_duration_secs_with_metadata(event, duration, Vec::new());
}

/// Record an event duration in seconds with ordered metadata.
pub fn record_event_duration_secs_with_metadata(
    event: impl Into<String>,
    duration: f64,
    metadata: impl IntoIterator<Item = MetadataEntry>,
) {
    let event = event.into();
    let metadata: Vec<_> = metadata.into_iter().collect();
    invoke(current(event_duration_listeners()), |callback| {
        callback(&event, duration, &metadata)
    });
}

/// Record an event start/end time without metadata.
pub fn record_event_time_span(event: impl Into<String>, start_time: f64, end_time: f64) {
    record_event_time_span_with_metadata(event, start_time, end_time, Vec::new());
}

/// Record an event start/end time with ordered metadata.
pub fn record_event_time_span_with_metadata(
    event: impl Into<String>,
    start_time: f64,
    end_time: f64,
    metadata: impl IntoIterator<Item = MetadataEntry>,
) {
    let event = event.into();
    let metadata: Vec<_> = metadata.into_iter().collect();
    invoke(current(event_time_span_listeners()), |callback| {
        callback(&event, start_time, end_time, &metadata)
    });
}

/// Record a scalar summary value without metadata.
pub fn record_scalar<V: Into<ScalarValue>>(event: impl Into<String>, value: V) {
    record_scalar_with_metadata(event, value, Vec::new());
}

/// Record a scalar summary value with ordered metadata.
pub fn record_scalar_with_metadata<V: Into<ScalarValue>>(
    event: impl Into<String>,
    value: V,
    metadata: impl IntoIterator<Item = MetadataEntry>,
) {
    let event = event.into();
    let value = value.into();
    let metadata: Vec<_> = metadata.into_iter().collect();
    invoke(current(scalar_listeners()), |callback| {
        callback(&event, value.clone(), &metadata)
    });
}

/// Register an event callback. Duplicate callback identities are retained.
pub fn register_event_listener(callback: EventListener) {
    append(event_listeners(), callback);
}

/// Register an event-duration callback. Duplicate callback identities are retained.
pub fn register_event_duration_secs_listener(callback: EventDurationListener) {
    append(event_duration_listeners(), callback);
}

/// Register an event-time-span callback. Duplicate callback identities are retained.
pub fn register_event_time_span_listener(callback: EventTimeSpanListener) {
    append(event_time_span_listeners(), callback);
}

/// Register a scalar callback. Duplicate callback identities are retained.
pub fn register_scalar_listener(callback: ScalarListener) {
    append(scalar_listeners(), callback);
}

/// Return an independent copy of the event callback list.
pub fn get_event_listeners() -> Vec<EventListener> {
    clone_list(event_listeners())
}

/// Return an independent copy of the duration callback list.
pub fn get_event_duration_listeners() -> Vec<EventDurationListener> {
    clone_list(event_duration_listeners())
}

/// Return an independent copy of the time-span callback list.
pub fn get_event_time_span_listeners() -> Vec<EventTimeSpanListener> {
    clone_list(event_time_span_listeners())
}

/// Return an independent copy of the scalar callback list.
pub fn get_scalar_listeners() -> Vec<ScalarListener> {
    clone_list(scalar_listeners())
}

/// Clear event, duration, and time-span listeners.
///
/// This intentionally preserves scalar listeners.  The upstream function's
/// `global` declaration omits `_scalar_listeners`, making its scalar assignment
/// local; matching that observable quirk is required for translation parity.
pub fn clear_event_listeners() {
    replace(event_listeners());
    replace(event_duration_listeners());
    replace(event_time_span_listeners());
}

/// Unregister the first matching duration callback identity.
pub fn unregister_event_duration_listener(
    callback: EventDurationListener,
) -> Result<(), UnregisterError> {
    remove_first(event_duration_listeners(), &callback, Arc::ptr_eq)
}

/// Unregister the first matching time-span callback identity.
pub fn unregister_event_time_span_listener(
    callback: EventTimeSpanListener,
) -> Result<(), UnregisterError> {
    remove_first(event_time_span_listeners(), &callback, Arc::ptr_eq)
}

/// Unregister the first matching event callback identity.
pub fn unregister_event_listener(callback: EventListener) -> Result<(), UnregisterError> {
    remove_first(event_listeners(), &callback, Arc::ptr_eq)
}

/// Unregister the first matching scalar callback identity.
pub fn unregister_scalar_listener(callback: ScalarListener) -> Result<(), UnregisterError> {
    remove_first(scalar_listeners(), &callback, Arc::ptr_eq)
}

#[macro_export]
macro_rules! record_event {
    ($event:expr $(,)?) => {{
        let __event = $event;
        $crate::_src::monitoring::record_event(__event)
    }};
    ($event:expr, $($key:expr => $value:expr),+ $(,)?) => {{
        let __event = $event;
        let metadata = vec![$(($key.to_string(), $crate::_src::monitoring::Metadata::from($value))),+];
        $crate::_src::monitoring::record_event_with_metadata(__event, metadata)
    }};
}

#[macro_export]
macro_rules! record_event_with_metadata {
    ($event:expr, $metadata:expr $(,)?) => {{
        let __event = $event;
        let __metadata = $metadata;
        $crate::_src::monitoring::record_event_with_metadata(__event, __metadata)
    }};
}

#[macro_export]
macro_rules! record_event_duration_secs {
    ($event:expr, $duration:expr $(,)?) => {{
        let __event = $event;
        let __duration = $duration;
        $crate::_src::monitoring::record_event_duration_secs(__event, __duration)
    }};
    ($event:expr, $duration:expr, $($key:expr => $value:expr),+ $(,)?) => {{
        let __event = $event;
        let __duration = $duration;
        let metadata = vec![$(($key.to_string(), $crate::_src::monitoring::Metadata::from($value))),+];
        $crate::_src::monitoring::record_event_duration_secs_with_metadata(__event, __duration, metadata)
    }};
}

#[macro_export]
macro_rules! record_event_duration_secs_with_metadata {
    ($event:expr, $duration:expr, $metadata:expr $(,)?) => {{
        let __event = $event;
        let __duration = $duration;
        let __metadata = $metadata;
        $crate::_src::monitoring::record_event_duration_secs_with_metadata(
            __event, __duration, __metadata,
        )
    }};
}

#[macro_export]
macro_rules! record_event_time_span {
    ($event:expr, $start:expr, $end:expr $(,)?) => {{
        let __event = $event;
        let __start = $start;
        let __end = $end;
        $crate::_src::monitoring::record_event_time_span(__event, __start, __end)
    }};
    ($event:expr, $start:expr, $end:expr, $($key:expr => $value:expr),+ $(,)?) => {{
        let __event = $event;
        let __start = $start;
        let __end = $end;
        let metadata = vec![$(($key.to_string(), $crate::_src::monitoring::Metadata::from($value))),+];
        $crate::_src::monitoring::record_event_time_span_with_metadata(
            __event, __start, __end, metadata,
        )
    }};
}

#[macro_export]
macro_rules! record_event_time_span_with_metadata {
    ($event:expr, $start:expr, $end:expr, $metadata:expr $(,)?) => {{
        let __event = $event;
        let __start = $start;
        let __end = $end;
        let __metadata = $metadata;
        $crate::_src::monitoring::record_event_time_span_with_metadata(
            __event, __start, __end, __metadata,
        )
    }};
}

#[macro_export]
macro_rules! record_scalar {
    ($event:expr, $value:expr $(,)?) => {{
        let __event = $event;
        let __value = $value;
        $crate::_src::monitoring::record_scalar(__event, __value)
    }};
    ($event:expr, $value:expr, $($key:expr => $metadata_value:expr),+ $(,)?) => {{
        let __event = $event;
        let __value = $value;
        let metadata = vec![$(($key.to_string(), $crate::_src::monitoring::Metadata::from($metadata_value))),+];
        $crate::_src::monitoring::record_scalar_with_metadata(__event, __value, metadata)
    }};
}

#[macro_export]
macro_rules! record_scalar_with_metadata {
    ($event:expr, $value:expr, $metadata:expr $(,)?) => {{
        let __event = $event;
        let __value = $value;
        let __metadata = $metadata;
        $crate::_src::monitoring::record_scalar_with_metadata(__event, __value, __metadata)
    }};
}

#[macro_export]
macro_rules! register_event_listener {
    ($callback:expr $(,)?) => {{ $crate::_src::monitoring::register_event_listener($callback) }};
}

#[macro_export]
macro_rules! register_event_duration_secs_listener {
    ($callback:expr $(,)?) => {{ $crate::_src::monitoring::register_event_duration_secs_listener($callback) }};
}

#[macro_export]
macro_rules! register_event_time_span_listener {
    ($callback:expr $(,)?) => {{ $crate::_src::monitoring::register_event_time_span_listener($callback) }};
}

#[macro_export]
macro_rules! register_scalar_listener {
    ($callback:expr $(,)?) => {{ $crate::_src::monitoring::register_scalar_listener($callback) }};
}

#[macro_export]
macro_rules! clear_event_listeners {
    () => {{ $crate::_src::monitoring::clear_event_listeners() }};
}

#[macro_export]
macro_rules! get_event_listeners {
    () => {{ $crate::_src::monitoring::get_event_listeners() }};
}

#[macro_export]
macro_rules! get_event_duration_listeners {
    () => {{ $crate::_src::monitoring::get_event_duration_listeners() }};
}

#[macro_export]
macro_rules! get_event_time_span_listeners {
    () => {{ $crate::_src::monitoring::get_event_time_span_listeners() }};
}

#[macro_export]
macro_rules! get_scalar_listeners {
    () => {{ $crate::_src::monitoring::get_scalar_listeners() }};
}

#[macro_export]
macro_rules! unregister_event_listener {
    ($callback:expr $(,)?) => {{ $crate::_src::monitoring::unregister_event_listener($callback) }};
}

#[macro_export]
macro_rules! unregister_event_duration_listener {
    ($callback:expr $(,)?) => {{ $crate::_src::monitoring::unregister_event_duration_listener($callback) }};
}

#[macro_export]
macro_rules! unregister_event_time_span_listener {
    ($callback:expr $(,)?) => {{ $crate::_src::monitoring::unregister_event_time_span_listener($callback) }};
}

#[macro_export]
macro_rules! unregister_scalar_listener {
    ($callback:expr $(,)?) => {{ $crate::_src::monitoring::unregister_scalar_listener($callback) }};
}
