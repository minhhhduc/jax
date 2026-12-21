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

//! Public monitoring API.

pub use crate::_src::monitoring::{
    BigInt, EventDurationListener, EventDurationListenerWithMetadata, EventListener,
    EventListenerWithMetadata, EventTimeSpanListener, EventTimeSpanListenerWithMetadata, Integer,
    Metadata, MetadataEntry, ScalarListener, ScalarListenerWithMetadata, ScalarValue,
    UnregisterError, clear_event_listeners, get_event_duration_listeners, get_event_listeners,
    get_event_time_span_listeners, get_scalar_listeners, record_event, record_event_duration_secs,
    record_event_duration_secs_with_metadata, record_event_time_span,
    record_event_time_span_with_metadata, record_event_with_metadata, record_scalar,
    record_scalar_with_metadata, register_event_duration_secs_listener, register_event_listener,
    register_event_time_span_listener, register_scalar_listener,
    unregister_event_duration_listener, unregister_event_listener,
    unregister_event_time_span_listener, unregister_scalar_listener,
};

pub use crate::{
    clear_event_listeners, get_event_duration_listeners, get_event_listeners,
    get_event_time_span_listeners, get_scalar_listeners, record_event, record_event_duration_secs,
    record_event_duration_secs_with_metadata, record_event_time_span,
    record_event_time_span_with_metadata, record_event_with_metadata, record_scalar,
    record_scalar_with_metadata, register_event_duration_secs_listener, register_event_listener,
    register_event_time_span_listener, register_scalar_listener,
    unregister_event_duration_listener, unregister_event_listener,
    unregister_event_time_span_listener, unregister_scalar_listener,
};

use crate::_src::core::CoreIrError;

/// Names exported by the baseline `jax.monitoring` facade.
pub const MONITORING_PUBLIC_EXPORTS: &[&str] = &[
    "clear_event_listeners",
    "record_event_duration_secs",
    "record_event_time_span",
    "record_event",
    "record_scalar",
    "register_event_duration_secs_listener",
    "register_event_listener",
    "register_event_time_span_listener",
    "register_scalar_listener",
    "unregister_event_duration_listener",
    "unregister_event_listener",
    "unregister_event_time_span_listener",
    "unregister_scalar_listener",
];

pub fn has_monitoring_export(name: &str) -> bool {
    MONITORING_PUBLIC_EXPORTS.contains(&name)
}

pub fn native_boundary(operation: &'static str) -> CoreIrError {
    CoreIrError::UnsupportedProvider { operation }
}
