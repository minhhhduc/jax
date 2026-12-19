//! Port of `jax/experimental/scheduling_groups.py` (scoped scheduling group stack).

use std::cell::RefCell;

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
