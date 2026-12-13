use std::sync::Arc;

use jax::_src::core::{CoreIrValue, SourceErrorClass};
use jax::_src::util::{
    immutable, immutable_deepcopy, immutable_delattr, immutable_getstate, immutable_setattr,
};

#[jax::_src::util::immutable]
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct ImmutableValue {
    name: String,
    value: u64,
}

#[test]
fn immutable_attribute_preserves_type_identity_and_derived_contracts() {
    let first = Arc::new(ImmutableValue {
        name: "café".to_owned(),
        value: 7,
    });
    let memo = ();
    let copied = ImmutableValue::__deepcopy__(&first, &memo);
    assert!(Arc::ptr_eq(&first, &copied));
    assert!(ImmutableValue::__getstate__(&first).is_none());
    assert_eq!(immutable_deepcopy(&first).value, 7);
    assert_eq!(
        format!("{:?}", *first),
        "ImmutableValue { name: \"café\", value: 7 }"
    );
    assert_eq!(first.as_ref(), copied.as_ref());
}

#[test]
fn immutable_state_is_ignored_and_mutation_errors_use_python_repr() {
    let value = ImmutableValue {
        name: "x".to_owned(),
        value: 1,
    };
    let state: CoreIrValue = Arc::new("ignored".to_owned());
    ImmutableValue::__setstate__(&value, Some(state));
    assert_eq!(value.value, 1);

    let assignment = value.__setattr__("naïve", 9_u64).unwrap_err();
    assert_eq!(assignment.class, SourceErrorClass::AttributeError);
    assert_eq!(assignment.message, "cannot assign to field 'naïve'");
    let deletion = value.__delattr__("naïve").unwrap_err();
    assert_eq!(deletion.class, SourceErrorClass::AttributeError);
    assert_eq!(deletion.message, "cannot delete field 'naïve'");
    assert_eq!(
        immutable_setattr("field").unwrap_err().class,
        SourceErrorClass::AttributeError
    );
    assert_eq!(
        immutable_delattr("field").unwrap_err().class,
        SourceErrorClass::AttributeError
    );
}

#[test]
fn function_and_bang_forms_return_the_same_identity() {
    let value = Arc::new(ImmutableValue {
        name: "same".to_owned(),
        value: 3,
    });
    let direct = immutable(Arc::clone(&value));
    let bang = jax::macros::_src::util::immutable!(Arc::clone(&value));
    assert!(Arc::ptr_eq(&value, &direct));
    assert!(Arc::ptr_eq(&value, &bang));
    assert!(immutable_getstate(&*value).is_none());
}
