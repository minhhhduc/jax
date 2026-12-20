//! Port of core cases from `jax/tests/scheduling_groups_test.py`.
use jax::experimental::scheduling_groups::{current_scheduling_group, enter_scheduling_group};

#[test]
fn scheduling_group_stack_nests_cleanly() {
    assert!(current_scheduling_group().is_none());
    {
        let _g1 = enter_scheduling_group("outer");
        assert_eq!(current_scheduling_group().as_deref(), Some("outer"));
        {
            let _g2 = enter_scheduling_group("inner");
            assert_eq!(current_scheduling_group().as_deref(), Some("inner"));
        }
        assert_eq!(current_scheduling_group().as_deref(), Some("outer"));
    }
    assert!(current_scheduling_group().is_none());
}

#[test]
fn scheduling_group_stack_removes_the_matching_guard_out_of_order() {
    let outer = enter_scheduling_group("outer");
    let inner = enter_scheduling_group("inner");

    drop(outer);
    assert_eq!(current_scheduling_group().as_deref(), Some("inner"));

    drop(inner);
    assert!(current_scheduling_group().is_none());
}
