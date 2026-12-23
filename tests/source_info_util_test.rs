use std::cell::RefCell;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::rc::Rc;

use num_bigint::BigInt;

use jax::_src::core::{SourceError, SourceErrorClass};
use jax::_src::source_info_util::{
    _summarize_frame, Frame, NameStack, NameStackEntry, Scope, SourceInfo, Transform,
    new_name_stack, new_name_stack_with_name, new_source_info,
};
use jax::_src::util::IndexProtocol;

fn hash<T: Hash>(value: &T) -> u64 {
    let mut hasher = DefaultHasher::new();
    value.hash(&mut hasher);
    hasher.finish()
}

struct RecordingIndex {
    label: &'static str,
    value: BigInt,
    events: Rc<RefCell<Vec<&'static str>>>,
    fails: bool,
}

impl IndexProtocol for RecordingIndex {
    fn source_index(&self) -> Result<BigInt, SourceError> {
        self.events.borrow_mut().push(self.label);
        if self.fails {
            Err(SourceError::new(
                SourceErrorClass::ProviderError,
                format!("{} failed", self.label),
            ))
        } else {
            Ok(self.value.clone())
        }
    }
}

fn names(stack: &NameStack) -> Vec<String> {
    stack
        .stack()
        .iter()
        .map(|entry| match entry {
            NameStackEntry::Scope(scope) => format!("scope:{}", scope.name()),
            NameStackEntry::Transform(transform) => format!("transform:{}", transform.name()),
        })
        .collect()
}

#[test]
fn scope_transform_are_immutable_named_tuple_values() {
    let scope = Scope::new("quoted 'name'");
    let transform = Transform::new("quoted 'name'");
    assert_eq!(scope.name(), "quoted 'name'");
    assert_eq!(transform.name(), "quoted 'name'");
    assert_eq!(scope, transform);
    assert_eq!(hash(&scope), hash(&transform));
    assert_eq!(format!("{scope:?}"), "Scope(name=\"quoted 'name'\")");
    assert_eq!(
        format!("{transform:?}"),
        "Transform(name=\"quoted 'name'\")"
    );
}

#[test]
fn name_stack_rendering_is_reverse_and_transform_aware() {
    let stack = NameStack::new()
        .extend("outer")
        .transform("jit")
        .transform("grad")
        .extend("inner")
        .transform("vmap");
    assert_eq!(stack.to_string(), "outer/jit(grad(inner))/vmap()");
    assert_eq!(stack.len(), 5);
    assert_eq!(
        names(&stack),
        [
            "scope:outer",
            "transform:jit",
            "transform:grad",
            "scope:inner",
            "transform:vmap"
        ]
    );
}

#[test]
fn empty_and_unicode_names_follow_source_behavior() {
    assert_eq!(new_name_stack().to_string(), "");
    assert_eq!(new_name_stack_with_name("").to_string(), "");
    assert_eq!(new_name_stack_with_name("δοκιμή").to_string(), "δοκιμή");
    assert_eq!(new_name_stack_with_name("δοκιμή").len(), 1);
    assert_eq!(format!("{:?}", new_name_stack()), "NameStack(stack=())");
    assert_eq!(
        format!("{:?}", new_name_stack_with_name("δοκιμή")),
        "NameStack(stack=(Scope(name='δοκιμή'),))"
    );
}

#[test]
fn name_stack_repr_uses_python_tuple_comma_rules_and_python_repr_quotes() {
    let one = NameStack::new().extend("a'b");
    let two = one
        .clone()
        .transform("\u{03b4}\u{03bf}\u{03ba}\u{03b9}\u{03bc}\u{03ae}");
    let three = two.clone().extend("line\nnext");
    assert_eq!(
        format!("{one:?}"),
        "NameStack(stack=(Scope(name=\"a'b\"),))"
    );
    assert_eq!(
        format!("{two:?}"),
        "NameStack(stack=(Scope(name=\"a'b\"), Transform(name='\u{03b4}\u{03bf}\u{03ba}\u{03b9}\u{03bc}\u{03ae}')))"
    );
    assert_eq!(
        format!("{three:?}"),
        "NameStack(stack=(Scope(name=\"a'b\"), Transform(name='\u{03b4}\u{03bf}\u{03ba}\u{03b9}\u{03bc}\u{03ae}'), Scope(name='line\\nnext')))"
    );
}

#[test]
fn name_stack_equality_ignores_entry_kind_but_rendering_does_not() {
    let scopes = NameStack::from_entries([NameStackEntry::Scope(Scope::new("x"))]);
    let transforms = NameStack::from_entries([NameStackEntry::Transform(Transform::new("x"))]);
    assert_eq!(scopes, transforms);
    assert_eq!(hash(&scopes), hash(&transforms));
    assert_eq!(scopes.to_string(), "x");
    assert_eq!(transforms.to_string(), "x()");
}

#[test]
fn add_and_radd_preserve_order_and_inputs() {
    let left = new_name_stack_with_name("left");
    let right = NameStack::new().transform("right");
    let expected_left = left.clone();
    let expected_right = right.clone();
    assert_eq!(left.add(&right).to_string(), "left/right()");
    assert_eq!(right.radd(&left).to_string(), "left/right()");
    assert_eq!(left.to_string(), expected_left.to_string());
    assert_eq!(right.to_string(), expected_right.to_string());
    assert_eq!((&left + &right).to_string(), "left/right()");
    assert_eq!((left.clone() + right.clone()).to_string(), "left/right()");
}

#[test]
fn slicing_matches_python_bounds_for_both_directions() {
    let stack = NameStack::new()
        .extend("a")
        .transform("b")
        .extend("c")
        .transform("d")
        .extend("e");
    let minus_two = -2_i32;
    let huge = BigInt::parse_bytes(b"999999999999999999999999", 10).unwrap();
    let minus_one = -1_i32;
    assert_eq!(
        names(&stack.slice(Some(&minus_two), None, None).unwrap()),
        ["transform:d", "scope:e"]
    );
    assert_eq!(
        names(&stack.slice(None, None, Some(&minus_one)).unwrap()),
        [
            "scope:e",
            "transform:d",
            "scope:c",
            "transform:b",
            "scope:a"
        ]
    );
    assert_eq!(
        names(&stack.slice(Some(&huge), None, None).unwrap()),
        Vec::<String>::new()
    );
    assert_eq!(
        names(&stack.slice(Some(&huge), None, Some(&minus_one)).unwrap()),
        [
            "scope:e",
            "transform:d",
            "scope:c",
            "transform:b",
            "scope:a"
        ]
    );
}

#[test]
fn zero_slice_step_is_a_source_value_error() {
    let stack = new_name_stack_with_name("x");
    let zero = 0_i32;
    let error = stack.slice(None, None, Some(&zero)).unwrap_err();
    assert_eq!(error.class, SourceErrorClass::ValueError);
    assert_eq!(error.to_string(), "slice step cannot be zero");
}

#[test]
fn fallible_slice_bounds_follow_step_start_stop_provider_order() {
    let stack = new_name_stack_with_name("a")
        .extend("b")
        .extend("c")
        .extend("d");
    let events = Rc::new(RefCell::new(Vec::new()));
    let start = RecordingIndex {
        label: "start",
        value: BigInt::from(1_i32),
        events: events.clone(),
        fails: false,
    };
    let stop = RecordingIndex {
        label: "stop",
        value: BigInt::from(3_i32),
        events: events.clone(),
        fails: false,
    };
    let step = RecordingIndex {
        label: "step",
        value: BigInt::from(1_i32),
        events: events.clone(),
        fails: false,
    };
    assert_eq!(
        names(
            &stack
                .slice_protocol(Some(&start), Some(&stop), Some(&step))
                .unwrap()
        ),
        ["scope:b", "scope:c"]
    );
    assert_eq!(&*events.borrow(), &["step", "start", "stop"]);
}

#[test]
fn fallible_slice_bound_errors_stop_in_source_order_and_preserve_source_error() {
    let stack = new_name_stack_with_name("a");
    for (failed_label, expected_events) in [
        ("step", vec!["step"]),
        ("start", vec!["step", "start"]),
        ("stop", vec!["step", "start", "stop"]),
    ] {
        let events = Rc::new(RefCell::new(Vec::new()));
        let make = |label| RecordingIndex {
            label,
            value: BigInt::from(if label == "step" { 1_i32 } else { 0_i32 }),
            events: events.clone(),
            fails: label == failed_label,
        };
        let error = stack
            .slice_protocol(
                Some(&make("start")),
                Some(&make("stop")),
                Some(&make("step")),
            )
            .unwrap_err();
        assert_eq!(error.class, SourceErrorClass::ProviderError);
        assert_eq!(error.to_string(), format!("{failed_label} failed"));
        assert_eq!(&*events.borrow(), &expected_events);
    }
}

#[test]
fn fallible_zero_step_returns_before_start_or_stop_provider_calls() {
    let stack = new_name_stack_with_name("x");
    let events = Rc::new(RefCell::new(Vec::new()));
    let start = RecordingIndex {
        label: "start",
        value: BigInt::from(0_i32),
        events: events.clone(),
        fails: true,
    };
    let stop = RecordingIndex {
        label: "stop",
        value: BigInt::from(1_i32),
        events: events.clone(),
        fails: true,
    };
    let step = RecordingIndex {
        label: "step",
        value: BigInt::from(0_i32),
        events: events.clone(),
        fails: false,
    };
    let error = stack
        .slice_protocol(Some(&start), Some(&stop), Some(&step))
        .unwrap_err();
    assert_eq!(error.class, SourceErrorClass::ValueError);
    assert_eq!(error.to_string(), "slice step cannot be zero");
    assert_eq!(&*events.borrow(), &["step"]);
}

#[test]
fn function_and_source_shaped_bang_macro_share_the_constructor() {
    let function = new_name_stack_with_name("macro");
    let bang_default = jax::macros::_src::source_info_util::new_name_stack!();
    let bang_named = jax::macros::_src::source_info_util::new_name_stack!("macro");
    assert_eq!(function, bang_named);
    assert_eq!(bang_default, new_name_stack());
}

#[test]
fn frame_preserves_fields_identity_equality_hash_and_python_repr() {
    let frame = Frame::new(
        "a'b.rs",
        "f\nname",
        BigInt::from(-7_i8),
        BigInt::from(0_u8),
        BigInt::from(10_u8).pow(30),
        BigInt::from(-11_i8),
    );
    assert_eq!(frame.file_name(), "a'b.rs");
    assert_eq!(frame.function_name(), "f\nname");
    assert_eq!(frame.start_line(), &BigInt::from(-7_i8));
    assert_eq!(frame.start_column(), &BigInt::from(0_u8));
    assert_eq!(frame.end_line(), &BigInt::from(10_u8).pow(30));
    assert_eq!(frame.end_column(), &BigInt::from(-11_i8));
    assert_eq!(
        format!("{:?}", frame),
        "Frame(file_name=\"a'b.rs\", function_name='f\\nname', start_line=-7, start_column=0, end_line=1000000000000000000000000000000, end_column=-11)"
    );
    assert_eq!(frame, frame.clone());
    assert_eq!(hash(&frame), hash(&frame.clone()));
}

#[test]
fn summarize_frame_uses_start_column_only_and_exact_spacing() {
    let zero = Frame::new(
        "ümlaut/file.rs",
        "fn name",
        BigInt::from(12_u8),
        BigInt::from(0_u8),
        BigInt::from(99_u8),
        BigInt::from(88_u8),
    );
    assert_eq!(_summarize_frame(&zero), "ümlaut/file.rs:12 (fn name)");

    let column = Frame::new(
        "",
        "",
        BigInt::from(-12_i8),
        BigInt::from(10_u8).pow(30),
        BigInt::from(1_u8),
        BigInt::from(2_u8),
    );
    assert_eq!(
        _summarize_frame(&column),
        ":-12:1000000000000000000000000000000 ()"
    );
}

#[test]
fn summarize_frame_macro_shares_core_and_evaluates_frame_once() {
    use std::sync::{Arc, Mutex};

    let calls = Arc::new(Mutex::new(0_u8));
    let seen = Arc::clone(&calls);
    let summary = jax::macros::_src::source_info_util::_summarize_frame!({
        *seen.lock().unwrap() += 1;
        Frame::new(
            "file",
            "function",
            BigInt::from(1_u8),
            BigInt::from(2_u8),
            BigInt::from(3_u8),
            BigInt::from(4_u8),
        )
    });
    assert_eq!(summary, "file:1:2 (function)");
    assert_eq!(*calls.lock().unwrap(), 1);
}

#[test]
fn new_source_info_has_no_traceback_and_an_empty_name_stack() {
    let info = new_source_info();

    assert!(info.traceback().is_none());
    assert!(info.name_stack().stack().is_empty());
}

#[test]
fn source_info_replace_keeps_unspecified_components() {
    let traceback: jax::_src::core::CoreIrValue = std::sync::Arc::new("traceback");
    let stack = new_name_stack_with_name("jit");
    let info = SourceInfo::new(Some(traceback.clone()), stack.clone());

    let replaced_stack = info.replace(None, Some(new_name_stack_with_name("vmap")));
    assert_eq!(replaced_stack.name_stack().stack().len(), 1);
    assert_eq!(
        replaced_stack.name_stack().stack(),
        new_name_stack_with_name("vmap").stack()
    );
    assert!(std::sync::Arc::ptr_eq(
        replaced_stack.traceback().expect("traceback retained"),
        &traceback
    ));

    let kept = info.replace(None, None);
    assert!(std::sync::Arc::ptr_eq(
        kept.traceback().expect("traceback retained"),
        &traceback
    ));
    assert_eq!(kept.name_stack().stack(), stack.stack());
}

#[test]
fn source_info_replace_accepts_both_components() {
    let stack = new_name_stack_with_name("while");
    let info = SourceInfo::new(None, NameStack::new());

    let replaced = info.replace(Some(std::sync::Arc::new(7_i32)), Some(stack.clone()));

    assert!(replaced.traceback().is_some());
    assert_eq!(replaced.name_stack().stack(), stack.stack());
}
