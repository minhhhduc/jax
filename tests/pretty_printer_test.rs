use std::sync::Arc;

use jax::_src::core::CoreIrValue;
use jax::_src::pretty_printer::{
    Color, Doc, Intensity, OutputFormat, brk, can_use_color, can_use_color_for, color, concat,
    format_doc, group, join, keyword, nest, nil, source_map, text, type_annotation,
};

fn plain(doc: &Doc, width: i64) -> String {
    format_doc(doc, width, false, OutputFormat::Text, false, " # ", None)
}

fn annotated(text_value: &str, annotation: &str) -> Doc {
    text(text_value, Some(annotation.to_owned()), None, None)
}

#[test]
fn plain_text_and_concatenation_render_in_order() {
    assert_eq!(plain(&nil(), 80), "");
    assert_eq!(plain(&text("hello", None, None, None), 80), "hello");
    let doc = concat(vec![
        text("a", None, None, None),
        text("b", None, None, None),
    ]);
    assert_eq!(plain(&doc, 80), "ab");
    assert_eq!(plain(&doc.add(&text("c", None, None, None)), 80), "abc");
}

#[test]
fn breaks_follow_the_enclosing_group_mode() {
    // Outside a group the initial mode is `break`, so a break is a newline.
    let ungrouped = concat(vec![
        text("a", None, None, None),
        brk(" "),
        text("b", None, None, None),
    ]);
    assert_eq!(plain(&ungrouped, 80), "a\nb");

    let laid_out = group(concat(vec![
        text("f(", None, None, None),
        nest(
            2,
            concat(vec![
                brk(" "),
                text("a", None, None, None),
                text(",", None, None, None),
                brk(" "),
                text("b", None, None, None),
            ]),
        ),
        text(")", None, None, None),
    ]));
    // Fits: breaks flatten to their text.
    assert_eq!(plain(&laid_out, 80), "f( a, b)");
    // Does not fit: breaks become newlines at the nested indentation.
    assert_eq!(plain(&laid_out, 6), "f(\n  a,\n  b)");
}

#[test]
fn annotations_are_appended_under_each_line() {
    // The first annotation trails its line; only further annotations of the
    // same line start on a new row.
    let single = annotated("x", "ann");
    assert_eq!(plain(&single, 80), "x # ann");

    let lines = concat(vec![
        annotated("aaa", "first"),
        brk(" "),
        annotated("b", "second"),
    ]);
    assert_eq!(plain(&lines, 80), "aaa # first\nb   # second");
}

#[test]
fn color_updates_emit_ansi_codes_when_enabled() {
    let doc = color(
        text("x", None, None, None),
        Some(Color::Red),
        None,
        Some(Intensity::Bright),
    );
    assert_eq!(
        format_doc(&doc, 80, true, OutputFormat::Text, false, " # ", None),
        "\u{1b}[31;1mx\u{1b}[39;22m"
    );
    assert_eq!(plain(&doc, 80), "x");
    // Terminal detection is environment-dependent; the mapping is not.
    assert!(!can_use_color_for(false));
    assert!(can_use_color_for(true));
    let _ = can_use_color();

    // The source helpers wrap their arguments in fixed colors.
    assert_eq!(
        format_doc(
            &type_annotation(text("T", None, None, None)),
            80,
            true,
            OutputFormat::Text,
            false,
            " # ",
            None
        ),
        "\u{1b}[35mT\u{1b}[39m"
    );
    assert_eq!(
        format_doc(
            &keyword(text("kw", None, None, None)),
            80,
            true,
            OutputFormat::Text,
            false,
            " # ",
            None
        ),
        "\u{1b}[34;1mkw\u{1b}[39;22m"
    );
}

#[test]
fn html_format_escapes_text_and_wraps_links() {
    let doc = text(
        "<a&b>",
        None,
        Some("anchor".to_owned()),
        Some("https://example.test".to_owned()),
    );
    assert_eq!(
        format_doc(&doc, 80, false, OutputFormat::Html, false, " # ", None),
        "<a id=\"anchor\" href=\"https://example.test\">&lt;a&amp;b&gt;</a>"
    );

    let colored = color(
        text("x", None, None, None),
        Some(Color::Red),
        Some(Color::Blue),
        None,
    );
    assert_eq!(
        format_doc(&colored, 80, true, OutputFormat::Html, false, " # ", None),
        "<span class=\"ansi-fg-31 ansi-bg-44\">x</span>"
    );
}

#[test]
fn source_maps_record_line_regions() {
    let first: CoreIrValue = Arc::new("first".to_owned());
    let second: CoreIrValue = Arc::new("second".to_owned());
    let doc = concat(vec![
        source_map(text("a", None, None, None), Arc::clone(&first)),
        source_map(text("b", None, None, None), Arc::clone(&second)),
    ]);
    let mut regions: Vec<Vec<(usize, usize, CoreIrValue)>> = Vec::new();
    let rendered = format_doc(
        &doc,
        80,
        false,
        OutputFormat::Text,
        false,
        " # ",
        Some(&mut regions),
    );
    assert_eq!(rendered, "ab");
    assert_eq!(regions.len(), 1);
    let line = &regions[0];
    assert_eq!(line.len(), 2);
    assert_eq!((line[0].0, line[0].1), (0, 1));
    assert!(Arc::ptr_eq(&line[0].2, &first));
    assert_eq!((line[1].0, line[1].1), (1, 2));
    assert!(Arc::ptr_eq(&line[1].2, &second));
}

#[test]
fn separable_lines_reset_color_per_line() {
    let doc = concat(vec![
        color(text("a", None, None, None), Some(Color::Red), None, None),
        brk(" "),
        text("b", None, None, None),
    ]);
    let rendered = format_doc(&doc, 80, true, OutputFormat::Text, true, " # ", None);
    // The color is reset before the newline, so the next line starts clean.
    assert_eq!(rendered, "\u{1b}[31ma\u{1b}[39m\nb");
}

#[test]
fn join_inserts_the_separator_and_handles_edges() {
    assert_eq!(plain(&join(brk(","), Vec::new()), 80), "");
    let single = text("only", None, None, None);
    assert_eq!(plain(&join(brk(","), vec![single.clone()]), 80), "only");
    let joined = join(
        text(",", None, None, None),
        vec![
            text("a", None, None, None),
            text("b", None, None, None),
            text("c", None, None, None),
        ],
    );
    assert_eq!(plain(&joined, 80), "a,b,c");
}

#[test]
fn repr_matches_the_native_doc_forms() {
    assert_eq!(nil().repr(), "nil");
    assert_eq!(
        text("t", Some("ann".to_owned()), None, None).repr(),
        "text(\"t\", annotation=\"ann\")"
    );
    assert_eq!(
        text(
            "t",
            None,
            Some("anchor".to_owned()),
            Some("href".to_owned())
        )
        .repr(),
        "text(\"t\", anchor=\"anchor\", href=\"href\")"
    );
    assert_eq!(
        concat(vec![text("a", None, None, None)]).repr(),
        "concat(text(\"a\"))"
    );
    assert_eq!(brk(" ").repr(), "break(\" \")");
    assert_eq!(
        group(text("g", None, None, None)).repr(),
        "group(text(\"g\"))"
    );
    assert_eq!(
        nest(2, text("n", None, None, None)).repr(),
        "nest(2, text(\"n\"))"
    );
    assert_eq!(
        color(
            text("c", None, None, None),
            Some(Color::Red),
            None,
            Some(Intensity::Dim)
        )
        .repr(),
        "color(text(\"c\"), red, None, dim)"
    );
    assert_eq!(
        source_map(
            text("s", None, None, None),
            Arc::new("src".to_owned()) as CoreIrValue
        )
        .repr(),
        "source(text(\"s\"), 'src')"
    );
}

#[test]
fn display_uses_the_default_format() {
    let doc = concat(vec![
        text("a", None, None, None),
        text("b", None, None, None),
    ]);
    assert_eq!(doc.to_string(), "ab");
    assert_eq!(format!("{doc:?}"), "concat(text(\"a\"), text(\"b\"))");
    assert_eq!(text("alpha", None, None, None).num_annotations(), 0);
    assert_eq!(annotated("x", "ann").num_annotations(), 1);
}
