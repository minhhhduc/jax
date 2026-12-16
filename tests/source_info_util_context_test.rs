use jax::_src::core::{SourceError, SourceErrorClass};
use jax::_src::source_info_util::{
    ExtendNameStack, Frame, JaxStackTraceBeforeTransformation, SetNameStack, TransformNameStack,
    current, current_name_stack, excluded_paths, has_user_context, included_paths,
    is_user_filename, new_name_stack, new_name_stack_with_name, register_exclusion,
    register_inclusion, reset_name_stack, set_current, summarize,
};

#[test]
fn default_context_is_empty() {
    assert!(current().name_stack().is_empty());
    assert!(current_name_stack().is_empty());
}

#[test]
fn extend_manager_pushes_a_scope_and_restores() {
    let mut manager = ExtendNameStack::new("vmap");
    let stack = manager.enter();
    assert_eq!(stack, new_name_stack_with_name("vmap"));
    assert_eq!(current_name_stack(), stack);
    assert_eq!(current_name_stack().to_string(), "vmap");
    manager.exit();
    assert!(current_name_stack().is_empty());
}

#[test]
fn transform_manager_pushes_a_transform_and_restores() {
    let mut manager = TransformNameStack::new("grad");
    let stack = manager.enter();
    assert_eq!(stack, new_name_stack().transform("grad"));
    assert!(current_name_stack().to_string().contains("grad"));
    manager.exit();
    assert!(current_name_stack().is_empty());
}

#[test]
fn set_and_reset_managers_replace_the_stack() {
    set_current(current().replace(None, Some(new_name_stack_with_name("outer"))));
    let mut manager = SetNameStack::new(new_name_stack_with_name("inner"));
    manager.enter();
    assert_eq!(current_name_stack(), new_name_stack_with_name("inner"));
    manager.exit();
    assert_eq!(current_name_stack(), new_name_stack_with_name("outer"));

    let mut reset = reset_name_stack();
    reset.enter();
    assert!(current_name_stack().is_empty());
    reset.exit();
    assert_eq!(current_name_stack(), new_name_stack_with_name("outer"));

    set_current(current().replace(None, Some(new_name_stack())));
}

#[test]
fn call_runs_under_the_context_and_restores_it() {
    let value = ExtendNameStack::new("outer").call(|| {
        assert!(current_name_stack().to_string().contains("outer"));
        let nested = TransformNameStack::new("inner").call(|| current_name_stack().to_string());
        assert!(nested.contains("inner"));
        assert!(nested.contains("outer"));
        7
    });
    assert_eq!(value, 7);
    assert!(current_name_stack().is_empty());

    let set_value = SetNameStack::new(new_name_stack_with_name("replacement"))
        .call(|| current_name_stack().to_string());
    assert_eq!(set_value, "replacement");
    assert!(current_name_stack().is_empty());
}

#[test]
fn call_restores_the_context_after_a_panic() {
    let previous = new_name_stack_with_name("survivor");
    set_current(current().replace(None, Some(previous.clone())));
    let result = std::panic::catch_unwind(|| {
        ExtendNameStack::new("doomed").call(|| -> () { panic!("boom") })
    });
    assert!(result.is_err());
    assert_eq!(current_name_stack(), previous);
    set_current(current().replace(None, Some(new_name_stack())));
}

#[test]
fn inclusion_and_exclusion_prefixes_decide_user_frames() {
    register_exclusion("ctx-test-excluded/");
    register_inclusion("ctx-test-excluded/included");

    assert!(!is_user_filename("ctx-test-excluded/internal.py"));
    assert!(is_user_filename("ctx-test-excluded/included/user.py"));
    // The source inclusion regex always accepts `_test.py` files.
    assert!(is_user_filename("ctx-test-excluded/internal_test.py"));
    assert!(is_user_filename("elsewhere/user.py"));

    assert!(excluded_paths().contains(&"ctx-test-excluded/".to_owned()));
    assert!(included_paths().contains(&"ctx-test-excluded/included".to_owned()));
}

#[test]
fn has_user_context_walks_the_cause_chain() {
    let inner =
        JaxStackTraceBeforeTransformation::new(JaxStackTraceBeforeTransformation::DEFAULT_MESSAGE);
    let outer = SourceError::with_cause(SourceErrorClass::TypeError, "outer failure", inner);
    assert!(has_user_context(&outer));

    let plain = SourceError::new(SourceErrorClass::ValueError, "plain");
    assert!(!has_user_context(&plain));

    let wrapped = SourceError::with_cause(SourceErrorClass::TypeError, "wrapped", plain);
    assert!(!has_user_context(&wrapped));
}

#[test]
fn summarize_renders_reversed_frame_text() {
    let first = Frame::new("outer.py", "outer_fn", 10, 0, 10, 0);
    let second = Frame::new("inner.py", "inner_fn", 42, 7, 42, 9);
    let frames = vec![first, second];

    assert_eq!(summarize(&frames, 1), "outer.py:10 (outer_fn)");
    assert_eq!(
        summarize(&frames, 2),
        "inner.py:42:7 (inner_fn)\nouter.py:10 (outer_fn)"
    );
    assert_eq!(summarize(&[], 3), "");
}
