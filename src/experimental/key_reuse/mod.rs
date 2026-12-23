//! Port of `jax/experimental/key_reuse` (static PRNG key reuse tracker).

use std::collections::BTreeSet;

use crate::_src::core::CoreIrError;
use crate::_src::errors::key_reuse_error;

/// Build the source-facing key-reuse error when traceback data is unavailable
/// at the Rust/native boundary.
pub fn key_reuse_error_with_source_traceback(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(key_reuse_error(message))
}

/// A scalar or element-wise mask attached to a key source/sink.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum KeyMask {
    None,
    All,
    Elements(Vec<bool>),
}

impl KeyMask {
    pub fn is_active(&self) -> bool {
        match self {
            Self::None => false,
            Self::All => true,
            Self::Elements(mask) => mask.iter().any(|&active| active),
        }
    }
}

impl From<bool> for KeyMask {
    fn from(active: bool) -> Self {
        if active { Self::All } else { Self::None }
    }
}

impl From<Vec<bool>> for KeyMask {
    fn from(mask: Vec<bool>) -> Self {
        if mask.iter().all(|&active| !active) {
            Self::None
        } else if mask.iter().all(|&active| active) {
            Self::All
        } else {
            Self::Elements(mask)
        }
    }
}

/// An input key consumed by a primitive or transformed function.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct Sink {
    idx: usize,
    mask: KeyMask,
}

impl Sink {
    pub fn new(idx: usize, mask: impl Into<KeyMask>) -> Self {
        Self {
            idx,
            mask: mask.into(),
        }
    }

    pub fn idx(&self) -> usize {
        self.idx
    }
    pub fn mask(&self) -> &KeyMask {
        &self.mask
    }
}

/// An output key newly available to a primitive or transformed function.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct Source {
    idx: usize,
    mask: KeyMask,
}

impl Source {
    pub fn new(idx: usize, mask: impl Into<KeyMask>) -> Self {
        Self {
            idx,
            mask: mask.into(),
        }
    }

    pub fn idx(&self) -> usize {
        self.idx
    }
    pub fn mask(&self) -> &KeyMask {
        &self.mask
    }
}

/// A key output forwarded from one input position.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct Forward {
    in_idx: usize,
    out_idx: usize,
}

impl Forward {
    pub fn new(in_idx: usize, out_idx: usize) -> Self {
        Self { in_idx, out_idx }
    }
    pub fn in_idx(&self) -> usize {
        self.in_idx
    }
    pub fn out_idx(&self) -> usize {
        self.out_idx
    }
}

#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum SignaturePart {
    Sink(Sink),
    Source(Source),
    Forward(Forward),
}

impl From<Sink> for SignaturePart {
    fn from(value: Sink) -> Self {
        Self::Sink(value)
    }
}

impl From<Source> for SignaturePart {
    fn from(value: Source) -> Self {
        Self::Source(value)
    }
}

impl From<Forward> for SignaturePart {
    fn from(value: Forward) -> Self {
        Self::Forward(value)
    }
}

/// The static key-flow contract for one primitive or transformed function.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct KeyReuseSignature {
    parts: std::collections::BTreeSet<SignaturePart>,
}

impl KeyReuseSignature {
    pub fn new<I, P>(parts: I) -> Self
    where
        I: IntoIterator<Item = P>,
        P: Into<SignaturePart>,
    {
        Self {
            parts: parts.into_iter().map(Into::into).collect(),
        }
    }

    pub fn sinks(&self) -> impl Iterator<Item = &Sink> {
        self.parts.iter().filter_map(|part| match part {
            SignaturePart::Sink(sink) => Some(sink),
            _ => None,
        })
    }

    pub fn sources(&self) -> impl Iterator<Item = &Source> {
        self.parts.iter().filter_map(|part| match part {
            SignaturePart::Source(source) => Some(source),
            _ => None,
        })
    }

    pub fn forwards(&self) -> impl Iterator<Item = &Forward> {
        self.parts.iter().filter_map(|part| match part {
            SignaturePart::Forward(forward) => Some(forward),
            _ => None,
        })
    }
}

/// Tracks consumed PRNG key IDs and reports duplicate use as a `ValueError`.
#[derive(Clone, Debug, Default)]
pub struct KeyReuseTracker {
    consumed: BTreeSet<u64>,
}

impl KeyReuseTracker {
    /// Create an empty tracker.
    pub fn new() -> Self {
        Self::default()
    }

    /// Mark `key_id` as consumed; returns an error if it was already consumed.
    pub fn consume(&mut self, key_id: u64) -> Result<(), CoreIrError> {
        if !self.consumed.insert(key_id) {
            return Err(CoreIrError::Source(key_reuse_error(format!(
                "PRNG key {key_id} was already consumed (key reuse detected)"
            ))));
        }
        Ok(())
    }

    /// Validate and apply the sink portion of a source key-flow signature.
    pub fn check_signature(
        &self,
        signature: &KeyReuseSignature,
        inputs: &[u64],
        function_name: &str,
    ) -> Result<(), CoreIrError> {
        for sink in signature.sinks() {
            if !sink.mask().is_active() {
                continue;
            }
            let Some(&key_id) = inputs.get(sink.idx()) else {
                return Err(CoreIrError::Source(key_reuse_error(format!(
                    "In {function_name}, sink {} out of range [0, {}]",
                    sink.idx(),
                    inputs.len()
                ))));
            };
            if self.is_consumed(key_id) {
                return Err(CoreIrError::Source(key_reuse_error(format!(
                    "In {function_name}, argument {} is already consumed.",
                    sink.idx()
                ))));
            }
        }
        Ok(())
    }

    /// Validate and apply the sink portion of a source key-flow signature.
    pub fn consume_signature(
        &mut self,
        signature: &KeyReuseSignature,
        inputs: &[u64],
        function_name: &str,
    ) -> Result<(), CoreIrError> {
        self.check_signature(signature, inputs, function_name)?;
        for sink in signature.sinks() {
            if sink.mask().is_active() {
                self.consumed.insert(inputs[sink.idx()]);
            }
        }
        Ok(())
    }

    /// Check whether `key_id` has already been consumed.
    pub fn is_consumed(&self, key_id: u64) -> bool {
        self.consumed.contains(&key_id)
    }

    /// Number of consumed keys recorded so far.
    pub fn consumed_count(&self) -> usize {
        self.consumed.len()
    }
}

/// Source `consume`: return the same key after marking it consumed.
pub fn consume(tracker: &mut KeyReuseTracker, key_id: u64) -> Result<u64, CoreIrError> {
    tracker.consume(key_id)?;
    Ok(key_id)
}

/// Source `assert_unconsumed` contract for a concrete key token.
pub fn assert_unconsumed(
    tracker: &KeyReuseTracker,
    key_id: u64,
    function_name: &str,
) -> Result<(), CoreIrError> {
    if tracker.is_consumed(key_id) {
        return Err(key_reuse_error_with_source_traceback(format!(
            "Expected key to not be consumed in {function_name}"
        )));
    }
    Ok(())
}

/// Source `assert_consumed` contract for a concrete key token.
pub fn assert_consumed(
    tracker: &KeyReuseTracker,
    key_id: u64,
    expected: bool,
    function_name: &str,
) -> Result<(), CoreIrError> {
    let consumed = tracker.is_consumed(key_id);
    if consumed != expected {
        let message = if expected {
            format!("Expected key to be consumed in {function_name}")
        } else {
            format!("Expected key to not be consumed in {function_name}")
        };
        return Err(key_reuse_error_with_source_traceback(message));
    }
    Ok(())
}

pub mod _core;
