//! Port of `jax/experimental/scheduling_groups.py` (scoped scheduling group stack).

use std::cell::RefCell;
use std::collections::BTreeMap;

use crate::_src::xla_metadata::{set_xla_metadata, XlaMetadataGuard};

thread_local! {
    static GROUP_STACK: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SchedulingGroup {
    pub name: String,
}

pub struct SchedulingGroupGuard;

impl Drop for SchedulingGroupGuard {
    fn drop(&mut self) {
        GROUP_STACK.with(|s| {
            s.borrow_mut().pop();
        });
    }
}

pub fn enter_scheduling_group(name: impl Into<String>) -> SchedulingGroupGuard {
    GROUP_STACK.with(|s| s.borrow_mut().push(name.into()));
    SchedulingGroupGuard
}

pub fn current_scheduling_group() -> Option<String> {
    GROUP_STACK.with(|s| s.borrow().last().cloned())
}

/// Port of upstream `scheduling_group(name) -> xla_metadata_call(scheduling_group=name)`.
pub fn scheduling_group(name: impl Into<String>) -> XlaMetadataGuard {
    let mut updates = BTreeMap::new();
    updates.insert("scheduling_group".to_owned(), Some(name.into()));
    set_xla_metadata(updates)
}
