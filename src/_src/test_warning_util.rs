//! Source `jax._src.test_warning_util`: thread-safe warning capture.
//!
//! The source installs a custom `warnings.showwarning` hook and keeps a
//! thread-local handler stack so tests can capture, ignore or promote warnings
//! without racing the process-wide Python warning state. The port installs
//! thread-local interceptors on the deprecation provider
//! ([`deprecations::push_warning_interceptor`]) instead.
//!
//! `ignore_warning`'s message filter keeps the source's `re.match` anchoring and
//! `.*` wildcards; other regular-expression syntax is matched literally.

use std::sync::{Arc, Mutex};

use super::deprecations::{self, Warning, WarningAction, WarningInterceptor, WarningScope};

/// Snapshot handle produced by [`record_warnings`].
pub struct WarningRecorder {
    warnings: Arc<Mutex<Vec<Warning>>>,
    _scope: WarningScope,
}

impl WarningRecorder {
    /// Recorded warnings, in delivery order.
    pub fn warnings(&self) -> Vec<Warning> {
        self.warnings
            .lock()
            .expect("warning recorder lock poisoned")
            .clone()
    }

    /// Removes and returns the recorded warnings.
    pub fn take(&self) -> Vec<Warning> {
        std::mem::take(
            &mut *self
                .warnings
                .lock()
                .expect("warning recorder lock poisoned"),
        )
    }

    pub fn len(&self) -> usize {
        self.warnings
            .lock()
            .expect("warning recorder lock poisoned")
            .len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Source `record_warnings`: capture every warning raised in this scope/thread.
pub fn record_warnings() -> WarningRecorder {
    let warnings: Arc<Mutex<Vec<Warning>>> = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&warnings);
    let interceptor: WarningInterceptor = Arc::new(move |warning: &Warning| {
        sink.lock()
            .expect("warning recorder lock poisoned")
            .push(warning.clone());
        Some(WarningAction::Handled)
    });
    let scope = deprecations::push_warning_interceptor(interceptor);
    WarningRecorder {
        warnings,
        _scope: scope,
    }
}

/// Guard for the promote/ignore scopes.
pub struct WarningGuard {
    _scope: WarningScope,
}

/// Source `raise_on_warnings`: promote any warning in this scope to an error.
pub fn raise_on_warnings() -> WarningGuard {
    let interceptor: WarningInterceptor = Arc::new(|_warning: &Warning| Some(WarningAction::Raise));
    WarningGuard {
        _scope: deprecations::push_warning_interceptor(interceptor),
    }
}

/// Source `ignore_warning`: ignore matching warnings.
///
/// `message` is a source-style pattern anchored like `re.match`; `category`
/// matches the warning category exactly (the port keeps categories as strings).
pub fn ignore_warning(message: Option<&str>, category: Option<&str>) -> WarningGuard {
    let pattern = message.map(ToOwned::to_owned);
    let wanted_category = category.map(ToOwned::to_owned);
    let interceptor: WarningInterceptor = Arc::new(move |warning: &Warning| {
        let category_matches = match &wanted_category {
            None => true,
            Some(category) => warning.category == *category,
        };
        if !category_matches {
            return None;
        }
        let message_matches = match &pattern {
            None => true,
            Some(pattern) => python_re_match(pattern, &warning.message),
        };
        message_matches.then_some(WarningAction::Handled)
    });
    WarningGuard {
        _scope: deprecations::push_warning_interceptor(interceptor),
    }
}

/// Source `install_threadsafe_warning_handlers`.
///
/// The port always routes emissions through the thread-local interceptor stack,
/// so there is no process-wide hook to install.
pub fn install_threadsafe_warning_handlers() {}

/// The source `re.match` subset used by [`ignore_warning`].
///
/// Supports a leading `^`, a trailing `$`, literal text and `.*` wildcards;
/// other regular-expression metacharacters are matched literally.
pub fn python_re_match(pattern: &str, text: &str) -> bool {
    let mut pat = pattern;
    if let Some(stripped) = pat.strip_prefix('^') {
        pat = stripped;
    }
    let anchor_end = pat.ends_with('$');
    if anchor_end {
        pat = &pat[..pat.len() - 1];
    }
    let segments: Vec<&str> = pat.split(".*").collect();
    let last_index = segments.len() - 1;
    let mut position = 0usize;
    for (index, segment) in segments.iter().enumerate() {
        if index == 0 {
            if !text[position..].starts_with(segment) {
                return false;
            }
            position += segment.len();
            continue;
        }
        if index == last_index && anchor_end {
            if !text[position..].ends_with(segment) {
                return false;
            }
            position = text.len();
            continue;
        }
        let Some(found) = text[position..].find(segment) else {
            return false;
        };
        position += found + segment.len();
    }
    if anchor_end {
        text.len() == position
    } else {
        true
    }
}
