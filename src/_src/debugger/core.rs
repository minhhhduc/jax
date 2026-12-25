//! Port of `jax/_src/debugger/core.py` (debugger backend registry).

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, OnceLock};

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};

/// Registered debugger callback receiving a formatted breakpoint message.
pub type DebuggerCallback = Arc<dyn Fn(&str) + Send + Sync>;

/// Runtime-provided debugger bindings. Values stay opaque until a debugger
/// backend chooses how to display or flatten them.
pub type DebuggerBindings = BTreeMap<String, CoreIrValue>;

/// Frame metadata supplied by the runtime boundary to the frontend.
#[derive(Clone)]
pub struct DebuggerFrameInfo {
    pub filename: String,
    pub locals: DebuggerBindings,
    pub code_context: String,
    pub source: Vec<String>,
    pub lineno: usize,
    pub source_start_line: usize,
}

impl DebuggerFrameInfo {
    pub fn new(
        filename: impl Into<String>,
        locals: DebuggerBindings,
        code_context: impl Into<String>,
        source: Vec<String>,
        lineno: usize,
        source_start_line: usize,
    ) -> Self {
        Self {
            filename: filename.into(),
            locals,
            code_context: code_context.into(),
            source,
            lineno,
            source_start_line,
        }
    }
}

/// Port of upstream `DebuggerFrame` metadata container.
#[derive(Clone)]
pub struct DebuggerFrame {
    pub filename: String,
    pub locals: DebuggerBindings,
    pub globals: DebuggerBindings,
    pub code_context: String,
    pub source: Vec<String>,
    pub lineno: usize,
    pub offset: Option<usize>,
}

impl DebuggerFrame {
    pub fn new(
        filename: impl Into<String>,
        locals: DebuggerBindings,
        globals: DebuggerBindings,
        code_context: impl Into<String>,
        source: Vec<String>,
        lineno: usize,
        offset: Option<usize>,
    ) -> Self {
        Self {
            filename: filename.into(),
            locals,
            globals,
            code_context: code_context.into(),
            source,
            lineno,
            offset,
        }
    }

    /// Builds the source-facing frame after runtime frame inspection.
    pub fn from_frame_info(info: DebuggerFrameInfo) -> Self {
        let offset = info.lineno.saturating_sub(info.source_start_line.max(1));
        let (source, offset) = if offset >= info.source.len() {
            (Vec::new(), None)
        } else {
            (info.source, Some(offset))
        };
        Self::new(
            info.filename,
            info.locals,
            BTreeMap::new(),
            info.code_context,
            source,
            info.lineno,
            offset,
        )
    }
}

/// Validates mutually exclusive breakpoint arguments matching upstream `breakpoint`.
pub fn validate_breakpoint_args(ordered: bool, has_token: bool) -> Result<(), CoreIrError> {
    if has_token && ordered {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "`ordered` and `token` are mutually exclusive arguments.",
        )));
    }
    Ok(())
}

/// Registers a debugger rejecting duplicates with the exact upstream error message.
pub fn try_register_debugger(
    name: &str,
    callback: DebuggerCallback,
    priority: i32,
) -> Result<(), CoreIrError> {
    let mut guard = registry().lock().expect("debugger registry poisoned");
    if guard.contains_key(name) {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!("Debugger with name \"{name}\" already registered."),
        )));
    }
    guard.insert(name.to_owned(), Entry { priority, callback });
    Ok(())
}

/// Retrieves the requested backend or highest-priority debugger matching `get_debugger`.
pub fn get_debugger(backend: Option<&str>) -> Result<DebuggerCallback, CoreIrError> {
    let guard = registry().lock().expect("debugger registry poisoned");
    if let Some(name) = backend
        && let Some(entry) = guard.get(name)
    {
        return Ok(Arc::clone(&entry.callback));
    }
    guard
        .values()
        .reduce(|best, entry| if entry.priority > best.priority { entry } else { best })
        .map(|e| Arc::clone(&e.callback))
        .ok_or_else(|| {
            CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                "No debuggers registered!",
            ))
        })
}

struct Entry {
    priority: i32,
    callback: DebuggerCallback,
}

fn registry() -> &'static Mutex<indexmap::IndexMap<String, Entry>> {
    static REG: OnceLock<Mutex<indexmap::IndexMap<String, Entry>>> = OnceLock::new();
    REG.get_or_init(|| Mutex::new(indexmap::IndexMap::new()))
}

/// Register a named debugger callback with priority (higher runs first).
pub fn register_debugger(name: &str, callback: DebuggerCallback, priority: i32) {
    registry()
        .lock()
        .expect("debugger registry poisoned")
        .insert(name.to_owned(), Entry { priority, callback });
}

/// List registered debugger names ordered by descending priority.
pub fn current_debuggers() -> Vec<String> {
    let guard = registry().lock().expect("debugger registry poisoned");
    let mut items: Vec<(&String, i32)> = guard.iter().map(|(k, v)| (k, v.priority)).collect();
    items.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
    items.into_iter().map(|(k, _)| k.clone()).collect()
}

/// Invoke the highest-priority registered debugger callback, if any.
pub fn breakpoint(message: &str) -> bool {
    let cb = {
        let guard = registry().lock().expect("debugger registry poisoned");
        guard
            .values()
            .reduce(|best, entry| if entry.priority > best.priority { entry } else { best })
            .map(|e| Arc::clone(&e.callback))
    };
    if let Some(callback) = cb {
        callback(message);
        true
    } else {
        false
    }
}
