//! Port of `jax/experimental/scheduling_groups.py` (scheduling group identifier).

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SchedulingGroup {
    pub name: String,
}
