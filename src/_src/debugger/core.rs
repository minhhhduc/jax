//! Port of `jax/_src/debugger/core.py` (debugger backend registry).

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, OnceLock};

/// Registered debugger callback receiving a formatted breakpoint message.
pub type DebuggerCallback = Arc<dyn Fn(&str) + Send + Sync>;

struct Entry {
    priority: i32,
    callback: DebuggerCallback,
}

fn registry() -> &'static Mutex<BTreeMap<String, Entry>> {
    static REG: OnceLock<Mutex<BTreeMap<String, Entry>>> = OnceLock::new();
    REG.get_or_init(|| Mutex::new(BTreeMap::new()))
}

/// Register a named debugger callback with priority (higher runs first).
pub fn register_debugger(name: &str, callback: DebuggerCallback, priority: i32) {
    registry().lock().expect("debugger registry poisoned").insert(
        name.to_owned(),
        Entry { priority, callback },
    );
}

/// List registered debugger names ordered by descending priority.
pub fn current_debuggers() -> Vec<String> {
    let guard = registry().lock().expect("debugger registry poisoned");
    let mut items: Vec<(&String, i32)> =
        guard.iter().map(|(k, v)| (k, v.priority)).collect();
    items.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
    items.into_iter().map(|(k, _)| k.clone()).collect()
}

/// Invoke the highest-priority registered debugger callback, if any.
pub fn breakpoint(message: &str) -> bool {
    let cb = {
        let guard = registry().lock().expect("debugger registry poisoned");
        guard
            .values()
            .max_by_key(|e| e.priority)
            .map(|e| Arc::clone(&e.callback))
    };
    if let Some(callback) = cb {
        callback(message);
        true
    } else {
        false
    }
}
