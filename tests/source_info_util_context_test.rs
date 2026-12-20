use jax::_src::core::{SourceError, SourceErrorClass};
use jax::_src::source_info_util::{
    ExtendNameStack, Frame, JaxStackTraceBeforeTransformation, SetNameStack, SourceInfo, Traceback,
    TracebackFrame, TransformNameStack, current, current_name_stack, excluded_paths,
    has_user_context, included_paths, is_user_filename, new_name_stack, new_name_stack_with_name,
    new_source_info, register_exclusion, register_inclusion, reset_name_stack, set_current,
    summarize, summarize_frames, traceback_handle,
};
use std::cell::Cell;
use std::sync::Arc;

#[test]
fn public_source_info_facade_exports_name_stack_contract() {
    let stack = jax::extend::source_info_util::new_name_stack();
    assert!(stack.is_empty());
    assert_eq!(jax::extend::source_info_util::current_name_stack(), stack);
}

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
    manager.exit().expect("exit");
    assert!(current_name_stack().is_empty());
}

#[test]
fn transform_manager_pushes_a_transform_and_restores() {
    let mut manager = TransformNameStack::new("grad");
    let stack = manager.enter();
    assert_eq!(stack, new_name_stack().transform("grad"));
    assert!(current_name_stack().to_string().contains("grad"));
    manager.exit().expect("exit");
    assert!(current_name_stack().is_empty());
}

#[test]
fn set_and_reset_managers_replace_the_stack() {
    set_current(current().replace(None, Some(new_name_stack_with_name("outer"))));
    let mut manager = SetNameStack::new(new_name_stack_with_name("inner"));
    manager.enter();
    assert_eq!(current_name_stack(), new_name_stack_with_name("inner"));
    manager.exit().expect("exit");
    assert_eq!(current_name_stack(), new_name_stack_with_name("outer"));

    let mut reset = reset_name_stack();
    reset.enter();
    assert!(current_name_stack().is_empty());
    reset.exit().expect("exit");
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
fn managers_retain_previous_state_and_report_unentered_exit() {
    let previous = new_name_stack_with_name("previous");
    set_current(current().replace(None, Some(previous.clone())));

    let mut extend = ExtendNameStack::new("extend");
    let error = extend.exit().unwrap_err();
    assert_eq!(error.class, SourceErrorClass::AttributeError);
    assert_eq!(
        error.message(),
        "'ExtendNameStackContextManager' object has no attribute 'prev'"
    );
    assert_eq!(current_name_stack(), previous);
    let first_extend = extend.enter();
    let second_extend = extend.enter();
    assert!(second_extend.to_string().contains("extend"));
    extend.exit().expect("repeated-enter exit");
    assert_eq!(current_name_stack(), first_extend);
    extend.exit().expect("repeated exit");
    assert_eq!(current_name_stack(), first_extend);

    let mut set = SetNameStack::new(new_name_stack_with_name("set"));
    let error = set.exit().unwrap_err();
    assert_eq!(error.class, SourceErrorClass::AttributeError);
    assert_eq!(
        error.message(),
        "'SetNameStackContextManager' object has no attribute 'prev'"
    );
    set.enter();
    set.enter();
    set.exit().expect("repeated-enter exit");
    assert_eq!(current_name_stack(), new_name_stack_with_name("set"));
    set.exit().expect("repeated exit");
    assert_eq!(current_name_stack(), new_name_stack_with_name("set"));

    let mut transform = TransformNameStack::new("transform");
    let error = transform.exit().unwrap_err();
    assert_eq!(error.class, SourceErrorClass::AttributeError);
    assert_eq!(
        error.message(),
        "'TransformNameStackContextManager' object has no attribute 'prev'"
    );
    transform.enter();
    transform.enter();
    transform.exit().expect("repeated-enter exit");
    assert!(current_name_stack().to_string().contains("transform"));
    transform.exit().expect("repeated exit");
    assert!(current_name_stack().to_string().contains("transform"));

    set_current(current().replace(None, Some(previous.clone())));
    let result: Result<(), SourceError> = ExtendNameStack::new("error").call(|| {
        Err(SourceError::new(
            SourceErrorClass::ValueError,
            "body failure",
        ))
    });
    assert_eq!(result.unwrap_err().message(), "body failure");
    assert_eq!(current_name_stack(), previous);
    set_current(current().replace(None, Some(new_name_stack())));
}

#[test]
fn user_context_swaps_source_info_and_retains_previous_state() {
    let traceback = traceback_handle(Traceback::new(Vec::new()));
    let previous = SourceInfo::new(
        Some(traceback.clone()),
        new_name_stack_with_name("previous"),
    );
    set_current(previous.clone());

    let target_stack = new_name_stack_with_name("user");
    let mut manager = jax::extend::source_info_util::user_context(None, Some(target_stack.clone()));
    let error = manager.exit().unwrap_err();
    assert_eq!(error.class, SourceErrorClass::AttributeError);
    assert_eq!(current_name_stack(), previous.name_stack().clone());

    manager.enter();
    assert_eq!(current_name_stack(), target_stack);
    assert!(Arc::ptr_eq(
        current().traceback().unwrap(),
        previous.traceback().unwrap()
    ));
    manager.exit().expect("exit restores previous");
    assert_eq!(current_name_stack(), previous.name_stack().clone());
    assert!(Arc::ptr_eq(
        current().traceback().unwrap(),
        previous.traceback().unwrap()
    ));
    manager.enter();
    manager.enter();
    manager.exit().expect("repeated-enter exit");
    assert_eq!(current_name_stack(), target_stack);
    manager.exit().expect("repeated exit");
    assert_eq!(current_name_stack(), target_stack);

    let mut macro_manager = jax::macros::extend::source_info_util::user_context!(
        Some(traceback.clone()),
        new_name_stack_with_name("macro-user")
    );
    macro_manager.enter();
    assert_eq!(current_name_stack(), new_name_stack_with_name("macro-user"));
    macro_manager.exit().expect("macro exit");
    assert_eq!(current_name_stack(), target_stack);

    set_current(new_source_info());
}

#[test]
fn public_factories_and_bang_forms_forward_the_same_context_managers() {
    let mut extend = jax::extend::source_info_util::extend_name_stack("function");
    let extended = extend.enter();
    assert_eq!(extended, new_name_stack_with_name("function"));
    assert_eq!(
        jax::extend::source_info_util::current_name_stack(),
        extended
    );
    extend.exit().expect("exit");
    assert!(jax::extend::source_info_util::current_name_stack().is_empty());

    let mut set = jax::extend::source_info_util::set_name_stack(new_name_stack_with_name("set"));
    set.enter();
    assert_eq!(
        jax::extend::source_info_util::current_name_stack(),
        new_name_stack_with_name("set")
    );
    set.exit().expect("exit");

    let mut transform = jax::macros::extend::source_info_util::transform_name_stack!("bang");
    assert_eq!(transform.enter(), new_name_stack().transform("bang"));
    transform.exit().expect("exit");

    let calls = Cell::new(0);
    let mut macro_manager = jax::macros::extend::source_info_util::extend_name_stack!({
        calls.set(calls.get() + 1);
        "once"
    });
    assert_eq!(calls.get(), 1);
    macro_manager.enter();
    assert_eq!(
        jax::extend::source_info_util::current_name_stack(),
        new_name_stack_with_name("once")
    );
    macro_manager.exit().expect("exit");

    let mut internal_manager =
        jax::macros::_src::source_info_util::set_name_stack!(new_name_stack_with_name("internal"));
    internal_manager.enter();
    assert_eq!(current_name_stack(), new_name_stack_with_name("internal"));
    internal_manager.exit().expect("exit");

    let fresh = jax::macros::extend::source_info_util::new_source_info!();
    assert!(
        jax::macros::extend::source_info_util::current!()
            .name_stack()
            .is_empty()
    );
    assert!(jax::macros::extend::source_info_util::current_name_stack!().is_empty());
    assert_eq!(
        jax::macros::extend::source_info_util::summarize!(&fresh),
        ""
    );
    let plain = SourceError::new(SourceErrorClass::ValueError, "plain");
    assert!(!jax::macros::_src::source_info_util::has_user_context!(
        &plain
    ));
    jax::macros::_src::source_info_util::register_inclusion!("macro-source-info-test/");
    assert!(jax::macros::_src::source_info_util::is_user_filename!(
        "macro-source-info-test/file.rs"
    ));
    let mut reset_macro = jax::macros::extend::source_info_util::reset_name_stack!();
    reset_macro.enter();
    reset_macro.exit().expect("macro reset exit");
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

    assert_eq!(summarize_frames(&frames, 1), "outer.py:10 (outer_fn)");
    assert_eq!(
        summarize_frames(&frames, 2),
        "inner.py:42:7 (inner_fn)\nouter.py:10 (outer_fn)"
    );
    assert_eq!(summarize_frames(&[], 3), "");

    let source_info = SourceInfo::new(
        Some(traceback_handle(Traceback::new(vec![
            TracebackFrame::new("outer.py", "outer_fn", 10, 0, 10, 0),
            TracebackFrame::new("inner.py", "inner_fn", 42, 7, 42, 9),
        ]))),
        new_name_stack(),
    );
    assert_eq!(summarize(&source_info, 1), "outer.py:10 (outer_fn)");
    assert_eq!(
        summarize(&source_info, 2),
        "inner.py:42:7 (inner_fn)\nouter.py:10 (outer_fn)"
    );
}
