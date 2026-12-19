//! Port of `jax/_src/xla_metadata.py` (scoped ambient XLA metadata context).

use std::cell::RefCell;
use std::collections::BTreeMap;

use crate::_src::xla_metadata_lib::{update_metadata, XlaMetadata};

thread_local! {
    static CURRENT_METADATA: RefCell<Option<XlaMetadata>> = const { RefCell::new(None) };
}

/// Returns a snapshot of the thread-local ambient XLA metadata.
pub fn current_xla_metadata() -> Option<XlaMetadata> {
    CURRENT_METADATA.with(|cell| cell.borrow().clone())
}

/// RAII guard restoring the previous thread-local XLA metadata on drop.
pub struct XlaMetadataGuard {
    prev: Option<XlaMetadata>,
    restore: bool,
}

impl Drop for XlaMetadataGuard {
    fn drop(&mut self) {
        if self.restore {
            let prev = self.prev.take();
            CURRENT_METADATA.with(|cell| {
                *cell.borrow_mut() = prev;
            });
        }
    }
}

/// Updates thread-local ambient XLA metadata for the lifetime of the returned guard.
pub fn set_xla_metadata(updates: BTreeMap<String, Option<String>>) -> XlaMetadataGuard {
    if updates.is_empty() {
        return XlaMetadataGuard {
            prev: None,
            restore: false,
        };
    }
    let prev = CURRENT_METADATA.with(|cell| {
        let old = cell.borrow().clone();
        let next = update_metadata(old.as_ref(), updates);
        *cell.borrow_mut() = next;
        old
    });
    XlaMetadataGuard {
        prev,
        restore: true,
    }
}

/// Temporarily clears ambient XLA metadata for the lifetime of the returned guard.
pub fn clear_xla_metadata() -> XlaMetadataGuard {
    let prev = CURRENT_METADATA.with(|cell| cell.borrow_mut().take());
    XlaMetadataGuard {
        prev,
        restore: true,
    }
}
