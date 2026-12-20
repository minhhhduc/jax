use num_bigint::BigInt;

use jax::_src::pretty_printer::{Doc, OutputFormat, brk, format_doc, group, text};
use jax::_src::source_info_util::{Frame, SourceInfo, new_name_stack_with_name, summarize_frames};
use jax::_src::sourcemap::{MappingsGenerator, decode_vlq, encode_vlq, serialize_mappings};

fn plain(doc: &Doc) -> String {
    format_doc(doc, 80, false, OutputFormat::Text, false, " # ", None)
}

#[test]
fn utility_contract_batch_preserves_metadata_rendering_and_vlq() {
    let stack = new_name_stack_with_name("jit").transform("grad");
    let source_info = SourceInfo::new(None, stack.clone());
    assert_eq!(source_info.name_stack().to_string(), "jit/grad()");
    assert_eq!(
        summarize_frames(
            &[Frame::new("model.py", "predict", 7_i64, 0_i64, 7_i64, 4_i64)],
            1,
        ),
        "model.py:7 (predict)"
    );
    assert_eq!(
        source_info
            .replace(None, Some(new_name_stack_with_name("vmap")))
            .name_stack()
            .to_string(),
        "vmap"
    );

    let doc = group(jax::_src::pretty_printer::concat(vec![
        text("a", None, None, None),
        brk(" "),
        text("b", None, None, None),
    ]));
    assert_eq!(plain(&doc), "a b");

    let value = BigInt::from(-123_i64);
    assert_eq!(decode_vlq(encode_vlq(&value)), Ok(value));
    let mut generator = MappingsGenerator::new();
    generator.new_group();
    generator.new_segment(&vec![BigInt::from(0_i64)]).unwrap();
    assert_eq!(serialize_mappings(&generator.mappings()), "A");
}
