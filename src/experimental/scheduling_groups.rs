//! Port of `jax/experimental/scheduling_groups.py` (scoped scheduling group stack).

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::_src::xla_metadata::{set_xla_metadata, XlaMetadataGuard};

thread_local! {
    static GROUP_STACK: RefCell<Vec<(u64, String)>> = const { RefCell::new(Vec::new()) };
}

static NEXT_GROUP_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SchedulingGroup {
    pub name: String,
}

pub struct SchedulingGroupGuard {
    id: u64,
}

impl Drop for SchedulingGroupGuard {
    fn drop(&mut self) {
        GROUP_STACK.with(|s| {
            let mut stack = s.borrow_mut();
            if let Some(index) = stack.iter().position(|(id, _)| *id == self.id) {
                stack.remove(index);
            }
        });
    }
}

pub fn enter_scheduling_group(name: impl Into<String>) -> SchedulingGroupGuard {
    let id = NEXT_GROUP_ID.fetch_add(1, Ordering::Relaxed);
    GROUP_STACK.with(|s| s.borrow_mut().push((id, name.into())));
    SchedulingGroupGuard { id }
}

pub fn current_scheduling_group() -> Option<String> {
    GROUP_STACK.with(|s| s.borrow().last().map(|(_, name)| name.clone()))
}

/// Port of upstream `scheduling_group(name) -> xla_metadata_call(scheduling_group=name)`.
pub fn scheduling_group(name: impl Into<String>) -> XlaMetadataGuard {
    let mut updates = BTreeMap::new();
    updates.insert("scheduling_group".to_owned(), Some(name.into()));
    set_xla_metadata(updates)
}
