use num_bigint::BigInt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};

use jax::_src::core::SourceErrorClass;
use jax::_src::sourcemap::{
    self, Mappings, MappingsGenerator, Segment, SourceMap, SourceMapError, SourceMapValue,
    SourceSequence,
};

fn integer(value: &str) -> BigInt {
    BigInt::parse_bytes(value.as_bytes(), 10).expect("test integer should parse")
}

fn segment(values: &[i64]) -> Segment {
    values.iter().map(|value| BigInt::from(*value)).collect()
}

fn mappings(lines: Vec<Vec<Segment>>) -> Mappings {
    SourceSequence::list(lines.into_iter().map(SourceSequence::list).collect())
}

struct CountedBytes {
    bytes: Vec<u8>,
    position: usize,
    consumed: Arc<AtomicUsize>,
}

impl Iterator for CountedBytes {
    type Item = u8;

    fn next(&mut self) -> Option<Self::Item> {
        let byte = self.bytes.get(self.position).copied()?;
        self.position += 1;
        self.consumed.fetch_add(1, Ordering::Relaxed);
        Some(byte)
    }
}

fn outer_mapping_handle(mappings: &Mappings) -> Arc<RwLock<Vec<Arc<SourceSequence<Segment>>>>> {
    match mappings {
        SourceSequence::List(handle) => Arc::clone(handle),
        SourceSequence::Tuple(_) => panic!("generator mappings must be list-backed"),
    }
}

fn assert_source_error(result: Result<(), SourceMapError>, class: SourceErrorClass, message: &str) {
    match result {
        Err(SourceMapError::Source(error)) => {
            assert_eq!(error.class, class);
            assert_eq!(error.message(), message);
        }
        other => panic!("expected source error, got {other:?}"),
    }
}

#[test]
fn vlq_round_trips_small_negative_and_unbounded_values() {
    for value in [
        BigInt::from(0_i8),
        BigInt::from(1_i8),
        BigInt::from(2_i8),
        BigInt::from(3_i8),
        BigInt::from(4_i8),
        BigInt::from(5_i8),
        BigInt::from(-1_i8),
        BigInt::from(-2_i8),
        BigInt::from(-3_i8),
        BigInt::from(-4_i8),
        BigInt::from(123_i64),
        BigInt::from(456_i64),
        BigInt::from(1024_i64),
        BigInt::from(1025_i64),
        integer("65536"),
        integer("2147483647"),
        integer("170141183460469231731687303715884105727"),
    ] {
        assert_eq!(
            sourcemap::decode_vlq(sourcemap::encode_vlq(&value)),
            Ok(value)
        );
    }
}

#[test]
fn segments_round_trip_source_map_field_lengths() {
    for encoded in [b"A".as_slice(), b"C", b"AAAA", b"ACDE", b"AACAA"] {
        let decoded = sourcemap::decode_segment(encoded.iter().copied()).unwrap();
        assert_eq!(sourcemap::encode_segment(&decoded), encoded);
    }
}

#[test]
fn mappings_generator_matches_upstream_relative_encoding() {
    let mut generator = MappingsGenerator::new();
    generator.new_group();
    generator.new_segment(&segment(&[0])).unwrap();
    generator.new_segment(&segment(&[0, 0, 0, 1])).unwrap();
    generator.new_group();
    generator.new_group();
    generator.new_segment(&segment(&[0, 0, 1, 0, 2])).unwrap();

    assert_eq!(
        sourcemap::serialize_mappings(&generator.mappings()),
        "A,AAAC;;AACDE"
    );
}

#[test]
fn source_map_json_round_trips_required_fields_and_null_sources() {
    let source_map = SourceMap::new(
        BigInt::from(3_i8),
        SourceSequence::list(vec!["foo.js".to_owned(), "bar.js".to_owned()]),
        SourceSequence::list(vec![None, None]),
        SourceSequence::list(vec![
            "src".to_owned(),
            "maps".to_owned(),
            "are".to_owned(),
            "fun".to_owned(),
        ]),
        mappings(vec![
            vec![segment(&[0]), segment(&[0, 0, 0, 1])],
            Vec::new(),
            vec![segment(&[0, 0, 1, 0, 2])],
        ]),
    );

    let json = source_map.to_json().unwrap();
    assert_eq!(SourceMap::from_json(&json).unwrap(), source_map);
}

#[test]
fn source_map_json_preserves_arbitrary_precision_version_and_nulls() {
    let version = "170141183460469231731687303715884105727";
    let json = format!(
        r#"{{"version":{version},"sources":["foo.js"],"sourcesContent":[null],"names":[],"mappings":"A"}}"#
    );

    let source_map = SourceMap::from_json(&json).unwrap();
    assert_eq!(
        source_map.version(),
        SourceMapValue::Json(sourcemap::JsonValue::Integer(integer(version)))
    );
    match source_map.sources_content() {
        SourceMapValue::Json(sourcemap::JsonValue::Array(values)) => {
            assert_eq!(values.snapshot(), vec![sourcemap::JsonValue::Null]);
            assert!(values.is_list());
        }
        other => panic!("unexpected sourcesContent value: {other:?}"),
    }
    assert!(source_map.to_json().unwrap().contains(version));
}

#[test]
fn invalid_vlq_mappings_and_generator_usage_are_reported() {
    assert!(matches!(
        sourcemap::decode_vlq([]),
        Err(SourceMapError::TruncatedVlq)
    ));
    assert!(matches!(
        sourcemap::decode_vlq(*b"!"),
        Err(SourceMapError::InvalidVlqByte(b'!'))
    ));
    assert!(matches!(
        sourcemap::deserialize_mappings("A,é"),
        Err(SourceMapError::NonAsciiMappings)
    ));
    assert_eq!(
        sourcemap::serialize_mappings(&sourcemap::deserialize_mappings("A,").unwrap()),
        "A"
    );
    assert!(matches!(
        sourcemap::deserialize_mappings("A,!"),
        Err(SourceMapError::InvalidVlqByte(b'!'))
    ));

    let mut generator = MappingsGenerator::new();
    assert_source_error(
        generator.new_segment(&[]),
        SourceErrorClass::AssertionError,
        "",
    );
    for length in 1..=6 {
        assert_source_error(
            generator.new_segment(&vec![BigInt::from(0_i8); length]),
            SourceErrorClass::RuntimeError,
            "No current group. Forgot to call new_group()?",
        );
    }
}

#[test]
fn mapping_line_stops_at_required_eof_and_resumes_after_semicolons() {
    assert_eq!(
        sourcemap::serialize_mappings(&sourcemap::deserialize_mappings("A,,AAAA").unwrap()),
        "A"
    );
    assert_eq!(
        sourcemap::serialize_mappings(&sourcemap::deserialize_mappings("AA,A").unwrap()),
        ""
    );
    assert_eq!(
        sourcemap::serialize_mappings(&sourcemap::deserialize_mappings("A,AA,!").unwrap()),
        "A"
    );
    assert_eq!(
        sourcemap::serialize_mappings(&sourcemap::deserialize_mappings("A,AA;AAAA").unwrap()),
        "A;AAAA"
    );
    assert_eq!(
        sourcemap::serialize_mappings(&sourcemap::deserialize_mappings("Ag").unwrap()),
        "A"
    );
}

#[test]
fn mappings_generator_new_segment_preserves_source_order_and_partial_state() {
    let mut len_two = MappingsGenerator::new();
    len_two.new_group();
    assert_source_error(
        len_two.new_segment(&segment(&[10, 20])),
        SourceErrorClass::IndexError,
        "tuple index out of range",
    );
    len_two.new_segment(&segment(&[11, 21, 31, 41])).unwrap();
    assert_eq!(sourcemap::serialize_mappings(&len_two.mappings()), "CC+ByC");

    let mut len_three = MappingsGenerator::new();
    len_three.new_group();
    assert_source_error(
        len_three.new_segment(&segment(&[10, 20, 30])),
        SourceErrorClass::IndexError,
        "tuple index out of range",
    );
    len_three.new_segment(&segment(&[11, 21, 31, 41])).unwrap();
    assert_eq!(
        sourcemap::serialize_mappings(&len_three.mappings()),
        "CCCyC"
    );

    let mut len_six = MappingsGenerator::new();
    len_six.new_group();
    assert_source_error(
        len_six.new_segment(&segment(&[5, 6, 7, 8, 9, 10])),
        SourceErrorClass::AssertionError,
        "invalid segment",
    );
    len_six.new_segment(&segment(&[6, 7, 8, 9])).unwrap();
    assert_eq!(sourcemap::serialize_mappings(&len_six.mappings()), "CCCC");
}

#[test]
fn optional_segment_fields_catch_only_source_eof() {
    assert_eq!(sourcemap::decode_segment(*b"Ag"), Ok(segment(&[0])));
    assert_eq!(
        sourcemap::decode_segment(*b"AAAAg"),
        Ok(segment(&[0, 0, 0, 0]))
    );
    assert_eq!(
        sourcemap::decode_segment(*b"AA"),
        Err(SourceMapError::TruncatedVlq)
    );
    assert_eq!(
        sourcemap::decode_segment(*b"AAA"),
        Err(SourceMapError::TruncatedVlq)
    );
    assert_eq!(
        sourcemap::decode_segment(*b"AAAA!"),
        Err(SourceMapError::InvalidVlqByte(b'!'))
    );
    assert_eq!(
        sourcemap::decode_segment(*b"AAAAg!"),
        Err(SourceMapError::InvalidVlqByte(b'!'))
    );
}

#[test]
fn segment_decoder_is_one_shot_and_leaves_trailing_bytes_unconsumed() {
    let consumed = Arc::new(AtomicUsize::new(0));
    let decoded = sourcemap::decode_segment(CountedBytes {
        bytes: b"AAAAAA".to_vec(),
        position: 0,
        consumed: Arc::clone(&consumed),
    })
    .unwrap();
    assert_eq!(decoded, segment(&[0, 0, 0, 0, 0]));
    assert_eq!(consumed.load(Ordering::Relaxed), 5);
}

#[test]
fn function_like_macros_share_vlq_and_mapping_implementations() {
    let value = BigInt::from(-123_i32);
    assert_eq!(jax::decode_vlq!(jax::encode_vlq!(&value)), Ok(value));
    let source_segment = segment(&[0, 0, 0, 1]);
    assert_eq!(jax::encode_segment!(&source_segment), b"AAAC");
    assert_eq!(
        jax::decode_segment!(jax::encode_segment!(&source_segment).into_iter()).unwrap(),
        source_segment
    );
    assert_eq!(jax::decode_segment!(*b"Ag"), Ok(segment(&[0])));
    assert_eq!(jax::decode_segment!(*b"AAAAg"), Ok(segment(&[0, 0, 0, 0])));
    assert_eq!(
        jax::decode_segment!(*b"AAAA!"),
        Err(SourceMapError::InvalidVlqByte(b'!'))
    );
    let raw_mappings = vec![vec![segment(&[0])]];
    assert_eq!(jax::serialize_mappings!(&raw_mappings), "A");
    assert_eq!(
        sourcemap::serialize_mappings(&jax::deserialize_mappings!("A").unwrap()),
        "A"
    );
}

#[test]
fn source_sequences_preserve_kind_and_live_list_aliases() {
    let list = SourceSequence::list(vec!["foo.js".to_owned()]);
    let alias = list.clone();
    let tuple = SourceSequence::tuple(vec!["foo.js".to_owned()]);

    assert_ne!(list, tuple);
    alias.push("bar.js".to_owned()).unwrap();
    assert_eq!(list.snapshot(), vec!["foo.js", "bar.js"]);
    assert_eq!(alias.len(), 2);
    assert_eq!(
        tuple.push("bar.js".to_owned()),
        Err(jax::_src::sourcemap::SourceSequenceError::ImmutableTuple)
    );
}

#[test]
fn source_map_getters_keep_live_content_and_python_repr() {
    let sources = SourceSequence::list(vec!["foo.js".to_owned()]);
    let source_map = SourceMap::new(
        BigInt::from(3_i8),
        sources.clone(),
        SourceSequence::list(vec![None]),
        SourceSequence::list(Vec::new()),
        mappings(vec![vec![segment(&[0])]]),
    );

    sources.push("bar.js".to_owned()).unwrap();
    assert_eq!(
        source_map.sources(),
        SourceMapValue::Strings(SourceSequence::list(vec![
            "foo.js".to_owned(),
            "bar.js".to_owned(),
        ]))
    );
    assert_eq!(
        format!("{source_map:?}"),
        "SourceMap(version=3, sources=['foo.js', 'bar.js'], sources_content=[None], names=[], mappings=[[(0,)]])"
    );
}

#[test]
fn mappings_generator_returns_live_alias_and_raw_segments_remain_serializable() {
    let mut generator = MappingsGenerator::new();
    let live = generator.mappings();
    generator.new_group();
    generator.new_segment(&segment(&[0])).unwrap();
    assert_eq!(sourcemap::serialize_mappings(&live), "A");

    let six_field = segment(&[0, 0, 0, 0, 0, 0]);
    assert!(!sourcemap::encode_segment(&six_field).is_empty());
    assert_eq!(
        sourcemap::serialize_mappings(&vec![vec![six_field]]),
        "AAAAAA"
    );
}

#[test]
fn mappings_generator_current_group_survives_outer_clear_and_remove() {
    for remove in [false, true] {
        let mut generator = MappingsGenerator::new();
        generator.new_group();
        let live = generator.mappings();
        let outer = outer_mapping_handle(&live);
        let original = if remove {
            outer.write().unwrap().remove(0)
        } else {
            let original = outer.read().unwrap()[0].clone();
            outer.write().unwrap().clear();
            original
        };

        generator.new_segment(&segment(&[0])).unwrap();

        assert_eq!(original.snapshot(), vec![segment(&[0])]);
        assert!(live.is_empty());
    }
}

#[test]
fn mappings_generator_current_group_survives_outer_reorder() {
    let mut generator = MappingsGenerator::new();
    generator.new_group();
    generator.new_group();
    let live = generator.mappings();
    let outer = outer_mapping_handle(&live);
    let (first, current) = {
        let groups = outer.read().unwrap();
        (groups[0].clone(), groups[1].clone())
    };

    outer.write().unwrap().swap(0, 1);
    generator.new_segment(&segment(&[5])).unwrap();

    assert!(first.snapshot().is_empty());
    assert_eq!(current.snapshot(), vec![segment(&[5])]);
}

#[test]
fn mappings_generator_current_group_survives_outer_tuple_replacement() {
    let mut generator = MappingsGenerator::new();
    generator.new_group();
    let live = generator.mappings();
    let outer = outer_mapping_handle(&live);
    let original = outer.read().unwrap()[0].clone();

    outer.write().unwrap()[0] = Arc::new(SourceSequence::tuple(Vec::new()));
    generator.new_segment(&segment(&[0])).unwrap();

    assert_eq!(original.snapshot(), vec![segment(&[0])]);
    assert!(outer.read().unwrap()[0].is_tuple());
}

#[test]
fn source_hash_uses_source_error_for_list_values() {
    let list_map = SourceMap::new(
        BigInt::from(3_i8),
        SourceSequence::list(vec!["foo.js".to_owned()]),
        SourceSequence::tuple(vec![None]),
        SourceSequence::tuple(Vec::new()),
        SourceSequence::tuple(vec![SourceSequence::tuple(vec![segment(&[0])])]),
    );
    let error = list_map.source_hash().unwrap_err();
    assert_eq!(error.class, jax::_src::core::SourceErrorClass::TypeError);
    assert_eq!(error.message, "unhashable type: 'list'");

    let tuple_map = SourceMap::new(
        BigInt::from(3_i8),
        SourceSequence::tuple(vec!["foo.js".to_owned()]),
        SourceSequence::tuple(vec![None]),
        SourceSequence::tuple(Vec::new()),
        SourceSequence::tuple(vec![SourceSequence::tuple(vec![segment(&[0])])]),
    );
    assert!(tuple_map.source_hash().is_ok());
}
