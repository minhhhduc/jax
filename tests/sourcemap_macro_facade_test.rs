use jax::_src::sourcemap::{Mappings, SourceMap, SourceMapValue, SourceSequence};
use num_bigint::BigInt;

fn mappings() -> Mappings {
    SourceSequence::list(Vec::new())
}

fn source_map() -> SourceMap {
    jax::_src::sourcemap::SourceMap!(
        BigInt::from(1_u8),
        SourceSequence::list(vec!["source.rs".to_owned()]),
        SourceSequence::list(vec![Some("content".to_owned())]),
        SourceSequence::list(vec!["name".to_owned()]),
        mappings(),
    )
}

#[test]
fn constructor_and_json_facades_use_shared_source_map_apis() {
    let source_map = source_map();
    let json = jax::macros::_src::sourcemap::SourceMap::to_json!(&source_map).unwrap();
    let decoded = jax::macros::_src::sourcemap::SourceMap::from_json!(&json).unwrap();
    assert_eq!(decoded.to_json().unwrap(), json);

    let facade_constructor = jax::macros::_src::sourcemap::SourceMap!(
        BigInt::from(1_u8),
        SourceSequence::list(vec!["source.rs".to_owned()]),
        SourceSequence::list(vec![Some("content".to_owned())]),
        SourceSequence::list(vec!["name".to_owned()]),
        mappings(),
    );
    assert_eq!(facade_constructor, source_map);
}

#[test]
fn constructor_macro_bindings_are_hygienic() {
    let version = BigInt::from(1_u8);
    let sources = SourceSequence::list(vec!["source.rs".to_owned()]);
    let sources_content = SourceSequence::list(vec![Some("content".to_owned())]);
    let names = SourceSequence::list(vec!["name".to_owned()]);
    let mappings = mappings();
    let source_map = jax::macros::_src::sourcemap::SourceMap!(
        version,
        sources,
        sources_content,
        names,
        mappings,
    );
    assert!(source_map.source_repr().contains("source.rs"));
}

#[test]
fn macros_evaluate_arguments_once_and_preserve_live_handles() {
    let mut calls = 0;
    let source_handle = SourceSequence::list(vec!["source.rs".to_owned()]);
    let source_map = jax::macros::_src::sourcemap::SourceMap!(
        {
            calls += 1;
            BigInt::from(1_u8)
        },
        {
            calls += 1;
            source_handle.clone()
        },
        {
            calls += 1;
            SourceSequence::list(vec![Some("content".to_owned())])
        },
        {
            calls += 1;
            SourceSequence::list(vec!["name".to_owned()])
        },
        {
            calls += 1;
            mappings()
        },
    );
    assert_eq!(calls, 5);

    if let SourceMapValue::Strings(SourceSequence::List(handle)) = source_map.sources() {
        handle.write().unwrap()[0] = std::sync::Arc::new("changed.rs".to_owned());
        assert!(source_map.source_repr().contains("changed.rs"));
    } else {
        panic!("constructor must retain list-backed source handles");
    }

    let mut json_calls = 0;
    let json = jax::macros::_src::sourcemap::SourceMap::to_json!({
        json_calls += 1;
        &source_map
    })
    .unwrap();
    assert_eq!(json_calls, 1);
    let decoded = jax::macros::_src::sourcemap::SourceMap::from_json!({
        json_calls += 1;
        json.as_str()
    })
    .unwrap();
    assert_eq!(json_calls, 2);
    assert_eq!(decoded.to_json().unwrap(), json);
}

#[test]
fn existing_sourcemap_macro_aliases_remain_available() {
    let value = BigInt::from(123_i64);
    let encoded = jax::macros::_src::sourcemap::encode_vlq!(&value);
    assert_eq!(
        jax::macros::_src::sourcemap::decode_vlq!(encoded),
        Ok(value)
    );
}
