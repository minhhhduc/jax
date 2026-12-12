use std::collections::{HashMap, hash_map::DefaultHasher};
use std::hash::{Hash, Hasher};

use jax::_src::frozen_dict::FrozenDict;

fn hash_of<T: Hash>(value: &T) -> u64 {
    let mut hasher = DefaultHasher::new();
    value.hash(&mut hasher);
    hasher.finish()
}

#[test]
fn copies_items_and_preserves_first_position_on_duplicate_keys() {
    let mut source = HashMap::from([(String::from("a"), 1), (String::from("b"), 2)]);
    let copied = FrozenDict::new(source.iter().map(|(key, value)| (key.clone(), *value)));
    source.insert(String::from("a"), 99);
    source.insert(String::from("c"), 3);

    let replaced = FrozenDict::new([
        (String::from("a"), 1),
        (String::from("b"), 2),
        (String::from("a"), 3),
    ]);
    assert_eq!(copied.get("a"), Some(&1));
    assert_eq!(copied.get("c"), None);
    assert_eq!(
        replaced
            .iter()
            .map(|(key, _)| key.as_str())
            .collect::<Vec<_>>(),
        ["a", "b"]
    );
    assert_eq!(replaced["a"], 3);
}

#[test]
fn equality_and_hash_ignore_insertion_order() {
    let first = FrozenDict::new([(String::from("a"), 1), (String::from("b"), 2)]);
    let second = FrozenDict::new([(String::from("b"), 2), (String::from("a"), 1)]);

    assert_eq!(first, second);
    assert_eq!(hash_of(&first), hash_of(&second));
}

#[test]
fn empty_and_missing_key_behavior() {
    let empty = FrozenDict::<String, i32>::empty();
    assert!(empty.is_empty());
    assert_eq!(empty.len(), 0);
    assert_eq!(empty.get("missing"), None);

    let nonempty = FrozenDict::new([(String::from("present"), 7)]);
    assert!(!nonempty.is_empty());
    assert_eq!(nonempty.len(), 1);
    assert_eq!(nonempty.get("missing"), None);
}

#[test]
#[should_panic(expected = "FrozenDict key not found")]
fn indexing_a_missing_key_panics() {
    let dict = FrozenDict::new([(String::from("present"), 7)]);
    let _ = dict["missing"];
}

#[test]
fn constructor_macro_uses_the_same_duplicate_and_order_rules() {
    let dict = jax::frozen_dict! {
        "first" => 1,
        "second" => 2,
        "first" => 3,
    };

    assert_eq!(dict.len(), 2);
    assert_eq!(
        dict.iter().map(|(key, _)| *key).collect::<Vec<_>>(),
        ["first", "second"]
    );
    assert_eq!(dict["first"], 3);
}

#[test]
fn iteration_over_a_reference_yields_keys_in_order() {
    let dict = FrozenDict::new([(String::from("first"), 1), (String::from("second"), 2)]);

    let keys = (&dict).into_iter().map(String::as_str).collect::<Vec<_>>();
    assert_eq!(keys, ["first", "second"]);
}

#[test]
fn formatting_uses_declared_rust_debug_and_display_forms() {
    let dict = FrozenDict::new([(String::from("a"), 1)]);

    assert_eq!(format!("{dict:?}"), r#"FrozenDict({"a": 1})"#);
    assert_eq!(format!("{dict}"), "FrozenDict({a: 1})");
}

#[test]
fn constructor_macro_evaluates_expressions_once_in_order() {
    let mut evaluation_order = Vec::new();
    let dict = jax::frozen_dict! {
        {
            evaluation_order.push("first-key");
            "first"
        } => {
            evaluation_order.push("first-value");
            1
        },
        {
            evaluation_order.push("second-key");
            "second"
        } => {
            evaluation_order.push("second-value");
            2
        },
    };

    assert_eq!(dict.len(), 2);
    assert_eq!(
        evaluation_order,
        ["first-key", "first-value", "second-key", "second-value"]
    );
}
