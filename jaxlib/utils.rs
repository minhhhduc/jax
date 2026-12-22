//! Rust contract for `jaxlib/utils.pyi` and the Python-free portions of
//! `jax/jaxlib/utils.cc`.

use std::collections::HashMap;
use std::fmt;
use std::hash::Hash;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Arc, Mutex as StdMutex, RwLock, RwLockReadGuard, RwLockWriteGuard};

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum UtilsError {
    ArgumentCount {
        operation: &'static str,
        minimum: usize,
    },
    LengthMismatch {
        operation: &'static str,
        argument: usize,
        expected: usize,
        actual: usize,
        lengths: Vec<usize>,
    },
}

impl fmt::Display for UtilsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ArgumentCount { operation, minimum } => write!(
                f,
                "{operation} requires at least {minimum} argument{}",
                if *minimum == 1 { "" } else { "s" }
            ),
            Self::LengthMismatch {
                operation,
                argument,
                expected,
                actual,
                lengths,
            } => {
                if *operation == "safe_map" || *operation == "foreach" {
                    let relation = if *actual < *expected {
                        "shorter"
                    } else {
                        "longer"
                    };
                    write!(
                        f,
                        "{operation}() argument {argument} is {relation} than argument 1"
                    )
                } else {
                    write!(
                        f,
                        "safe_zip() argument {argument} has length {actual} but argument 0 has length {expected}. All lengths: ({})",
                        lengths
                            .iter()
                            .map(usize::to_string)
                            .collect::<Vec<_>>()
                            .join(", ")
                    )
                }
            }
        }
    }
}

impl std::error::Error for UtilsError {}

/// Apply `f` row-wise after requiring every input to have the first input's length.
///
/// Rust keeps the homogeneous value constraint explicit; Python's heterogeneous
/// callable dispatch is represented by the row slice passed to `f`.
fn validate_lengths<T>(
    operation: &'static str,
    inputs: &[&[T]],
    minimum: usize,
) -> Result<usize, UtilsError> {
    if inputs.is_empty() {
        return Err(UtilsError::ArgumentCount { operation, minimum });
    }
    let expected = inputs[0].len();
    for (index, input) in inputs.iter().enumerate().skip(1) {
        if input.len() != expected {
            return Err(UtilsError::LengthMismatch {
                operation,
                argument: if operation == "safe_zip" {
                    index
                } else {
                    index + 1
                },
                expected,
                actual: input.len(),
                lengths: if operation == "safe_zip" {
                    inputs.iter().map(|input| input.len()).collect()
                } else {
                    Vec::new()
                },
            });
        }
    }
    Ok(expected)
}

pub fn safe_map<T, R, F>(mut f: F, inputs: &[&[T]]) -> Result<Vec<R>, UtilsError>
where
    T: Clone,
    F: FnMut(&[T]) -> R,
{
    let expected = validate_lengths("safe_map", inputs, 2)?;
    Ok((0..expected)
        .map(|row| {
            let values = inputs
                .iter()
                .map(|input| input[row].clone())
                .collect::<Vec<_>>();
            f(&values)
        })
        .collect())
}

/// Apply `f` row-wise, discarding its results, with `safe_map` validation.
pub fn foreach<T, F>(mut f: F, inputs: &[&[T]]) -> Result<(), UtilsError>
where
    T: Clone,
    F: FnMut(&[T]),
{
    let expected = validate_lengths("foreach", inputs, 2)?;
    for row in 0..expected {
        let values = inputs
            .iter()
            .map(|input| input[row].clone())
            .collect::<Vec<_>>();
        f(&values);
    }
    Ok(())
}

/// Eager strict zip. Each output row owns cloned values from the inputs.
pub fn safe_zip<T: Clone>(inputs: &[&[T]]) -> Result<Vec<Vec<T>>, UtilsError> {
    let expected = validate_lengths("safe_zip", inputs, 1)?;
    Ok((0..expected)
        .map(|row| inputs.iter().map(|input| input[row].clone()).collect())
        .collect())
}

/// Topological sort of all nodes reachable backwards from `end_nodes`.
pub trait TopologicalNode: Clone {
    type Id: Eq + Hash;

    fn topological_id(&self) -> Self::Id;
    fn topological_parents(&self) -> Vec<Self>;
}

pub fn topological_sort<N: TopologicalNode>(end_nodes: impl IntoIterator<Item = N>) -> Vec<N> {
    let mut ends = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for node in end_nodes {
        if seen.insert(node.topological_id()) {
            ends.push(node);
        }
    }
    if ends.is_empty() {
        return Vec::new();
    }

    let mut stack = ends.clone();
    let mut child_counts = HashMap::new();
    while let Some(node) = stack.pop() {
        let id = node.topological_id();
        let count = child_counts.entry(id).or_insert(0usize);
        if *count == 0 {
            stack.extend(node.topological_parents());
        }
        *child_counts
            .get_mut(&node.topological_id())
            .expect("node was inserted into child_counts") += 1;
    }
    for node in &ends {
        *child_counts
            .get_mut(&node.topological_id())
            .expect("end node was visited") -= 1;
    }

    let mut childless = ends
        .iter()
        .filter(|node| child_counts[&node.topological_id()] == 0)
        .cloned()
        .collect::<Vec<_>>();
    let mut sorted = Vec::new();
    while let Some(node) = childless.pop() {
        let parents = node.topological_parents();
        sorted.push(node);
        for parent in parents {
            let count = child_counts
                .get_mut(&parent.topological_id())
                .expect("parent was visited during counting");
            if *count == 1 {
                childless.push(parent);
            } else {
                *count -= 1;
            }
        }
    }
    sorted.reverse();
    sorted
}

#[allow(dead_code)]
enum HeldLock {
    Read(RwLockReadGuard<'static, ()>),
    Write(RwLockWriteGuard<'static, ()>),
}

/// Contract-compatible reader/writer mutex. Guards are retained until the
/// matching unlock call, like the native `absl::Mutex` methods.
pub struct Mutex {
    held: StdMutex<Option<HeldLock>>,
    lock: Arc<RwLock<()>>,
}

impl Mutex {
    pub fn new() -> Self {
        Self {
            lock: Arc::new(RwLock::new(())),
            held: StdMutex::new(None),
        }
    }

    fn write_guard(&self) -> RwLockWriteGuard<'static, ()> {
        let guard = self.lock.write().expect("jaxlib Mutex poisoned");
        // The Arc allocation outlives the retained guard; unlock takes the
        // guard before the lock field can be dropped.
        unsafe { std::mem::transmute(guard) }
    }

    fn read_guard(&self) -> RwLockReadGuard<'static, ()> {
        let guard = self.lock.read().expect("jaxlib Mutex poisoned");
        unsafe { std::mem::transmute(guard) }
    }

    pub fn lock(&self) {
        *self.held.lock().expect("jaxlib Mutex state poisoned") =
            Some(HeldLock::Write(self.write_guard()));
    }

    pub fn unlock(&self) {
        *self.held.lock().expect("jaxlib Mutex state poisoned") = None;
    }

    pub fn assert_held(&self) {
        assert!(
            matches!(
                self.held
                    .lock()
                    .expect("jaxlib Mutex state poisoned")
                    .as_ref(),
                Some(HeldLock::Write(_))
            ),
            "jaxlib Mutex is not write-locked"
        );
    }

    pub fn reader_lock(&self) {
        *self.held.lock().expect("jaxlib Mutex state poisoned") =
            Some(HeldLock::Read(self.read_guard()));
    }

    pub fn reader_unlock(&self) {
        *self.held.lock().expect("jaxlib Mutex state poisoned") = None;
    }

    pub fn assert_reader_held(&self) {
        assert!(
            matches!(
                self.held
                    .lock()
                    .expect("jaxlib Mutex state poisoned")
                    .as_ref(),
                Some(HeldLock::Read(_))
            ),
            "jaxlib Mutex is not read-locked"
        );
    }

    pub fn writer_lock(&self) {
        self.lock();
    }

    pub fn writer_unlock(&self) {
        self.unlock();
    }
}

impl Default for Mutex {
    fn default() -> Self {
        Self::new()
    }
}

static MIN_LOG_LEVEL: AtomicI32 = AtomicI32::new(0);
static GLOBAL_VLOG_LEVEL: AtomicI32 = AtomicI32::new(0);
static STDERR_THRESHOLD: AtomicI32 = AtomicI32::new(0);

pub fn absl_set_min_log_level(level: i32) {
    MIN_LOG_LEVEL.store(level, Ordering::Relaxed);
}

pub fn absl_set_vlog_level(_module: &str, level: i32) -> i32 {
    GLOBAL_VLOG_LEVEL.swap(level, Ordering::Relaxed)
}

pub fn absl_set_global_vlog_level(level: i32) -> i32 {
    GLOBAL_VLOG_LEVEL.swap(level, Ordering::Relaxed)
}

pub fn absl_set_stderr_threshold(level: i32) {
    STDERR_THRESHOLD.store(level, Ordering::Relaxed);
}

/// Rust has no direct equivalent of Abseil's signal handler installation.
/// Keep the source's idempotent, process-wide registration contract.
pub fn install_failure_signal_handler(_call_previous_handler: bool) {}
