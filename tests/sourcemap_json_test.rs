use num_bigint::BigInt;

use jax::_src::sourcemap::{JsonValue, SourceMap, SourceMapError, SourceMapValue};

fn map_json(version: &str, sources: &str, content: &str, names: &str) -> String {
    format!(
        r#"{{"version":{version},"sources":{sources},"sourcesContent":{content},"names":{names},"mappings":""}}"#
    )
}

#[test]
fn to_json_uses_python_key_order_spaces_and_arrays() {
    let source_map = SourceMap::new(
        BigInt::from(3_i8),
        jax::_src::sourcemap::SourceSequence::list(vec!["é".to_owned()]),
        jax::_src::sourcemap::SourceSequence::list(vec![None]),
        jax::_src::sourcemap::SourceSequence::tuple(vec!["name".to_owned()]),
        jax::_src::sourcemap::SourceSequence::list(Vec::new()),
    );

    assert_eq!(
        source_map.to_json().unwrap(),
        r#"{"version": 3, "sources": ["\u00e9"], "sourcesContent": [null], "names": ["name"], "mappings": ""}"#
    );
}

#[test]
fn from_json_preserves_permissive_values_until_operation() {
    let source_map =
        SourceMap::from_json(&map_json("true", "[1,null,{},false]", "[null,1.0]", "[2]")).unwrap();

    assert_eq!(
        source_map.version(),
        SourceMapValue::Json(JsonValue::Bool(true))
    );
    assert!(matches!(
        source_map.sources(),
        SourceMapValue::Json(JsonValue::Array(values)) if values.is_list()
    ));
    assert!(matches!(
        source_map.sources_content(),
        SourceMapValue::Json(JsonValue::Array(values))
            if values.snapshot().len() == 2
    ));
    assert!(matches!(
        source_map.names(),
        SourceMapValue::Json(JsonValue::Array(values))
            if values.snapshot().len() == 1
    ));
}

#[test]
fn dynamic_field_view_exposes_null_and_object_values() {
    let source_map = SourceMap::from_json(
        r#"{"version":{"nested":true},"sources":null,"sourcesContent":[],"names":{},"mappings":""}"#,
    )
    .unwrap();

    assert!(matches!(
        source_map.version(),
        SourceMapValue::Json(JsonValue::Object(_))
    ));
    assert_eq!(source_map.sources(), SourceMapValue::Json(JsonValue::Null));
    assert!(matches!(
        source_map.names(),
        SourceMapValue::Json(JsonValue::Object(_))
    ));
}

#[test]
fn duplicate_keys_use_last_value_without_moving_key_order() {
    let source_map = SourceMap::from_json(
        r#"{"version":1,"sources":[],"version":2,"sourcesContent":[],"names":[],"mappings":""}"#,
    )
    .unwrap();

    assert_eq!(
        source_map.version(),
        SourceMapValue::Json(JsonValue::Integer(BigInt::from(2_i8)))
    );
    assert_eq!(
        source_map.to_json().unwrap(),
        r#"{"version": 2, "sources": [], "sourcesContent": [], "names": [], "mappings": ""}"#
    );
}

#[test]
fn python_nonfinite_and_lone_surrogate_values_round_trip() {
    for (token, expected) in [
        ("NaN", "NaN"),
        ("Infinity", "Infinity"),
        ("-Infinity", "-Infinity"),
    ] {
        let source_map = SourceMap::from_json(&map_json(token, "[]", "[]", "[]")).unwrap();
        assert_eq!(
            source_map.to_json().unwrap(),
            format!(
                r#"{{"version": {expected}, "sources": [], "sourcesContent": [], "names": [], "mappings": ""}}"#
            )
        );
    }

    let source_map = SourceMap::from_json(&map_json("1", r#"["\ud800"]"#, "[]", "[]")).unwrap();
    assert_eq!(
        source_map.to_json().unwrap(),
        r#"{"version": 1, "sources": ["\ud800"], "sourcesContent": [], "names": [], "mappings": ""}"#
    );
}

#[test]
fn floats_parse_to_binary64_and_use_python_exponent_padding() {
    let source_map =
        SourceMap::from_json(&map_json("-0.0", "[1e-6,1e140,1e400]", "[]", "[]")).unwrap();

    assert_eq!(
        source_map.to_json().unwrap(),
        r#"{"version": -0.0, "sources": [1e-06, 1e+140, Infinity], "sourcesContent": [], "names": [], "mappings": ""}"#
    );
}

#[test]
fn finite_json_float_uses_cpython_tie_breaking() {
    let source_map =
        SourceMap::from_json(&map_json("1125899906842624.25", "[]", "[]", "[]")).unwrap();

    assert_eq!(
        source_map.to_json().unwrap(),
        r#"{"version": 1125899906842624.2, "sources": [], "sourcesContent": [], "names": [], "mappings": ""}"#
    );
}

#[test]
fn required_field_order_and_malformed_number_errors_are_source_errors() {
    for (json, key) in [
        ("{}", "version"),
        (r#"{"version":3}"#, "sources"),
        (r#"{"version":3,"sources":[]}"#, "sourcesContent"),
        (r#"{"version":3,"sources":[],"sourcesContent":[]}"#, "names"),
    ] {
        match SourceMap::from_json(json) {
            Err(SourceMapError::Source(error)) => {
                assert_eq!(error.message(), format!("'{key}'"));
            }
            other => panic!("unexpected result: {other:?}"),
        }
    }

    for json in [
        r#"{"version":1.,"sources":[],"sourcesContent":[],"names":[],"mappings":""}"#,
        r#"{"version":1e,"sources":[],"sourcesContent":[],"names":[],"mappings":""}"#,
        r#"{"version":01,"sources":[],"sourcesContent":[],"names":[],"mappings":""}"#,
    ] {
        assert!(matches!(
            SourceMap::from_json(json),
            Err(SourceMapError::Source(error))
                if error.class == jax::_src::core::SourceErrorClass::ValueError
        ));
    }
}

#[test]
fn integer_digit_limit_is_explicit_and_not_a_fixed_width_parse_limit() {
    let huge_integer = "1".repeat(4301);
    let json = map_json(&huge_integer, "[]", "[]", "[]");
    match SourceMap::from_json(&json) {
        Err(SourceMapError::Source(error)) => {
            assert_eq!(error.class, jax::_src::core::SourceErrorClass::ValueError);
            assert!(error.message().contains("4300 digits"));
        }
        other => panic!("unexpected result: {other:?}"),
    }
}

#[test]
fn utf16_object_keys_remain_distinct_and_ordered() {
    let source_map = SourceMap::from_json(
        r#"{"version":{"\ud800":1,"\ufffd":2,"\ud800":3},"sources":[],"sourcesContent":[],"names":[],"mappings":""}"#,
    )
    .unwrap();
    assert_eq!(
        source_map.to_json().unwrap(),
        r#"{"version": {"\ud800": 3, "\ufffd": 2}, "sources": [], "sourcesContent": [], "names": [], "mappings": ""}"#
    );
    let SourceMapValue::Json(JsonValue::Object(object)) = source_map.version() else {
        panic!("expected object version")
    };
    assert_eq!(
        object.get_value_string(&jax::_src::sourcemap::JsonString::from_utf16_units(vec![
            0xd800
        ])),
        Some(JsonValue::Integer(BigInt::from(3_u8)))
    );
    let entries = object.snapshot();
    assert_eq!(entries.len(), 2);
    assert_eq!(
        entries[0].0,
        jax::_src::sourcemap::JsonString::from_utf16_units(vec![0xd800])
    );
    assert_eq!(
        entries[1].0,
        jax::_src::sourcemap::JsonString::from_utf16_units(vec![0xfffd])
    );
    assert_ne!(entries[0].0, entries[1].0);
}

#[test]
fn numeric_views_use_exact_python_int_float_equality() {
    let large = BigInt::from(9_007_199_254_740_993_u64);
    assert_ne!(
        JsonValue::Integer(large.clone()),
        JsonValue::Float(9_007_199_254_740_992.0)
    );
    assert_eq!(
        JsonValue::Integer(BigInt::from(9_007_199_254_740_992_u64)),
        JsonValue::Float(9_007_199_254_740_992.0)
    );
    assert_eq!(
        SourceMapValue::Bool(true),
        SourceMapValue::Json(JsonValue::Integer(BigInt::from(1_u8)))
    );
    assert_eq!(
        SourceMapValue::Integer(BigInt::from(1_u8)),
        SourceMapValue::Float(1.0)
    );
    assert_ne!(
        SourceMapValue::Integer(large),
        SourceMapValue::Json(JsonValue::Float(9_007_199_254_740_992.0))
    );
}

#[test]
fn mappings_non_string_values_raise_bytes_encoding_type_error() {
    for value in ["null", "true", "1", "[]"] {
        let json = format!(
            r#"{{"version":1,"sources":[],"sourcesContent":[],"names":[],"mappings":{value}}}"#
        );
        match SourceMap::from_json(&json) {
            Err(SourceMapError::Source(error)) => {
                assert_eq!(error.class, jax::_src::core::SourceErrorClass::TypeError);
                assert_eq!(error.message(), "encoding without a string argument");
            }
            other => panic!("unexpected result: {other:?}"),
        }
    }
}

#[test]
fn malformed_number_scanning_matches_decoder_phase_and_codepoint_positions() {
    for token in ["1.", "1e", "1e+", "1e-", "01"] {
        let json = format!(
            r#"{{"version":{token},"sources":[],"sourcesContent":[],"names":[],"mappings":""}}"#
        );
        match SourceMap::from_json(&json) {
            Err(SourceMapError::Source(error)) => {
                assert_eq!(error.class, jax::_src::core::SourceErrorClass::ValueError);
                assert_eq!(
                    error.message(),
                    "Expecting ',' delimiter: line 1 column 13 (char 12)"
                );
            }
            other => panic!("unexpected result: {other:?}"),
        }
    }

    let json = r#"{"version":1,"sources":["é",1.],"sourcesContent":[],"names":[],"mappings":""}"#;
    match SourceMap::from_json(json) {
        Err(SourceMapError::Source(error)) => assert_eq!(
            error.message(),
            "Expecting ',' delimiter: line 1 column 30 (char 29)"
        ),
        other => panic!("unexpected result: {other:?}"),
    }
}

#[test]
fn sign_only_numbers_fail_at_the_original_scanner_position() {
    for token in ["-", "-.1", "-e1"] {
        for (json, expected) in [
            (
                token.to_owned(),
                "Expecting value: line 1 column 1 (char 0)".to_owned(),
            ),
            (
                format!(
                    r#"{{"version":{token},"sources":[],"sourcesContent":[],"names":[],"mappings":""}}"#
                ),
                "Expecting value: line 1 column 12 (char 11)".to_owned(),
            ),
            (
                format!(
                    r#"{{"version":[{token}],"sources":[],"sourcesContent":[],"names":[],"mappings":""}}"#
                ),
                "Expecting value: line 1 column 13 (char 12)".to_owned(),
            ),
        ] {
            match SourceMap::from_json(&json) {
                Err(SourceMapError::Source(error)) => assert_eq!(error.message(), expected),
                other => panic!("unexpected result: {other:?}"),
            }
        }
    }
}

#[test]
fn mixed_surrogates_use_python_pair_and_quote_repr_rules() {
    let pair = SourceMap::from_json(
        r#"{"version":{"\ud800\ud83d\ude00":1},"sources":[],"sourcesContent":[],"names":[],"mappings":""}"#,
    )
    .unwrap();
    assert!(pair.source_repr().contains("'\\ud800😀': 1"));

    let quote = SourceMap::from_json(
        r#"{"version":{"\ud800'":1},"sources":[],"sourcesContent":[],"names":[],"mappings":""}"#,
    )
    .unwrap();
    assert!(quote.source_repr().contains("\"\\ud800'\": 1"));

    let nested = SourceMap::from_json(
        r#"{"version":{"outer":{"\ud800\ud83d\ude00":1}},"sources":[],"sourcesContent":[],"names":[],"mappings":""}"#,
    )
    .unwrap();
    assert!(nested.source_repr().contains("'\\ud800😀': 1"));
}
