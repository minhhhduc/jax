//! Port of `jax/tests/source_info_test.py`.

use jax::_src::source_info_util::{NameStack, Scope, Transform};

#[test]
fn scope_and_transform_wrap_stack_entries() {
    let mut stack = Vec::new();
    Scope::new("fn").wrap(&mut stack);
    Transform::new("grad").wrap(&mut stack);
    assert_eq!(stack.len(), 1);
    assert!(stack[0].contains("fn"));
    assert!(stack[0].contains("grad"));

    let ns = NameStack::new().extend("a").extend("b");
    assert_eq!(ns.stack().len(), 2);
}
