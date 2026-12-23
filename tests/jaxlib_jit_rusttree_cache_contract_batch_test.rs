use std::collections::BTreeMap;

use jaxlib::_jax::jax_jit::{_ArgSignatureOfValue, PyArgValue, parse_arguments};
use jaxlib::_jax::rusttree::{
    DictKey, RustTreeKey, RustTreeValue, SequenceKey, all_leaves, default_registry,
};
use jaxlib::weakref_lru_cache::{strong_lru_cache, weakref_lru_cache};

#[test]
fn rusttree_contract_flattens_round_trips_and_formats_keys() {
    let registry = default_registry();
    let mut dict = BTreeMap::new();
    dict.insert("b".to_owned(), RustTreeValue::leaf("2"));
    dict.insert("a".to_owned(), RustTreeValue::leaf("1"));
    let tree = RustTreeValue::Tuple(vec![
        RustTreeValue::List(vec![RustTreeValue::leaf("x"), RustTreeValue::None]),
        RustTreeValue::Dict(dict),
    ]);

    let (leaves, treedef) = registry.flatten(&tree, None).unwrap();
    assert_eq!(leaves.len(), 3);
    assert_eq!(treedef.unflatten(&leaves).unwrap(), tree);
    assert_eq!(treedef.num_leaves(), 3);
    assert!(all_leaves(&registry, &[RustTreeValue::leaf("x")]));
    assert_eq!(SequenceKey::new(2).to_string(), "[2]");
    assert_eq!(DictKey::new("a").to_string(), "['a']");
    assert!(matches!(
        RustTreeKey::Sequence(SequenceKey::new(0)),
        RustTreeKey::Sequence(_)
    ));
}

#[test]
fn jax_jit_contract_sorts_keywords_and_builds_argument_signature() {
    let registry = default_registry();
    let positional = vec![RustTreeValue::leaf("dynamic"), RustTreeValue::leaf("static")];
    let keywords = vec![RustTreeValue::leaf("z"), RustTreeValue::leaf("a")];
    let names = vec!["zeta".to_owned(), "alpha".to_owned()];
    let (signature, flat) = parse_arguments(
        &positional,
        &keywords,
        &names,
        &[1],
        &["zeta".to_owned()],
        &registry,
    )
    .unwrap();
    assert_eq!(
        flat,
        vec![RustTreeValue::leaf("dynamic"), RustTreeValue::leaf("a")]
    );
    assert_eq!(signature.static_arg_names(), &["zeta"]);
    assert_eq!(signature.dynamic_arg_names(), &["alpha"]);
    assert_eq!(
        _ArgSignatureOfValue(
            &PyArgValue::Array {
                dtype: "f32".to_owned(),
                shape: vec![2, 3],
                weak_type: false
            },
            false,
        )
        .shape(),
        &[2, 3]
    );
}

#[test]
fn cache_contract_preserves_lru_metadata_and_repr() {
    let mut weak = weakref_lru_cache(Some(2)).unwrap();
    assert_eq!(weak.call(b"a", b"1"), b"1");
    assert_eq!(weak.call(b"a", b"ignored"), b"1");
    assert_eq!(weak.cache_info().hits(), 1);
    assert_eq!(weak.cache_info().misses(), 1);
    assert_eq!(
        weak.cache_info().to_string(),
        "WeakrefLRUCache(hits=1, misses=1, maxsize=2, currsize=1)"
    );

    let mut strong = strong_lru_cache(Some(1)).unwrap();
    strong.call(b"x", b"value");
    strong.call(b"y", b"other");
    assert_eq!(strong.cache_info().currsize(), 1);
    assert!(strong.cache_keys().iter().any(|key| key == b"y"));
}
