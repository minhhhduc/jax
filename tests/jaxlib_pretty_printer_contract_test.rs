use std::sync::Arc;

use jaxlib::_pretty_printer::{self as pp, Color, Intensity, OutputFormat};

#[test]
fn jaxlib_pretty_printer_document_contract() {
    assert_eq!(Color::Black.code(), 30);
    assert_eq!(Color::Magenta.name(), "magenta");
    assert_eq!(Intensity::Normal.code(), 22);
    assert_eq!(OutputFormat::Text as u8, 0);
    assert_eq!(OutputFormat::Html as u8, 1);

    let doc = pp::group(pp::concat(vec![
        pp::text("a", None, None, None),
        pp::brk(" "),
        pp::color(
            pp::text("b", Some("note".to_owned()), None, None),
            Some(Color::Blue),
            None,
            Some(Intensity::Bright),
        ),
    ]));
    assert_eq!(
        doc._format(80, false, OutputFormat::Text, false, " # ", None),
        "a b # note"
    );
    assert_eq!(
        doc.repr(),
        "group(concat(text(\"a\"), break(\" \"), color(text(\"b\", annotation=\"note\"), blue, None, bright)))"
    );
    assert_eq!(
        doc.add(&pp::text("!", None, None, None))._format(
            80,
            false,
            OutputFormat::Text,
            false,
            " # ",
            None
        ),
        "a b! # note"
    );
}

#[test]
fn jaxlib_pretty_printer_source_map_contract() {
    let source = Arc::new(String::from("source-a"));
    let doc = pp::source_map(pp::text("x", None, None, None), source);
    let mut source_map = Vec::new();
    assert_eq!(
        doc._format(
            80,
            false,
            OutputFormat::Text,
            false,
            " # ",
            Some(&mut source_map)
        ),
        "x"
    );
    assert_eq!(source_map.len(), 1);
    assert_eq!(source_map[0][0].0, 0);
    assert_eq!(source_map[0][0].1, 1);
}
