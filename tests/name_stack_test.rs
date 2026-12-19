//! Port of `jax/tests/name_stack_test.py`.

use jax::_src::source_info_util::NameStack;

#[test]
fn name_stack_extend_and_transform_are_immutable() {
    let empty = NameStack::new();
    assert!(empty.stack().is_empty());

    let s1 = empty.extend("layer1");
    assert!(empty.stack().is_empty());
    assert_eq!(s1.stack().len(), 1);

    let s2 = s1.transform("jvp");
    assert_eq!(s1.stack().len(), 1);
    assert_eq!(s2.stack().len(), 2);
}
