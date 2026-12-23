//! Source `jax._src.pretty_printer` and the native `_pretty_printer` engine:
//! a Wadler/Lindig strictly-pretty document printer with annotations, ANSI/HTML
//! color, links and source maps.
//!
//! The document algebra follows `jaxlib/_pretty_printer.cc`: `fit` is `fits`
//! over the group remainder, `sparse` rejects annotation runs split by breaks,
//! and annotation lines are appended under each rendered line.
//!
//! Terminal color detection keeps the source `sys.stdout.isatty()` branch;
//! the IPython/Colab probes have no Rust equivalent.

use std::sync::Arc;

use super::core::CoreIrValue;

/// Source `_pretty_printer.Color`; the discriminant is the ANSI SGR code.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum Color {
    Black = 30,
    Red = 31,
    Green = 32,
    Yellow = 33,
    Blue = 34,
    Magenta = 35,
    Cyan = 36,
    White = 37,
    Reset = 39,
}

impl Color {
    pub const fn code(self) -> u8 {
        self as u8
    }

    /// Source `ColorToString`.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Black => "black",
            Self::Red => "red",
            Self::Green => "green",
            Self::Yellow => "yellow",
            Self::Blue => "blue",
            Self::Magenta => "magenta",
            Self::Cyan => "cyan",
            Self::White => "white",
            Self::Reset => "reset",
        }
    }
}

/// Source `_pretty_printer.Intensity`; the discriminant is the ANSI SGR code.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum Intensity {
    Normal = 22,
    Dim = 2,
    Bright = 1,
}

impl Intensity {
    pub const fn code(self) -> u8 {
        self as u8
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::Dim => "dim",
            Self::Bright => "bright",
        }
    }
}

/// Source `_pretty_printer.OutputFormat`.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum OutputFormat {
    Text,
    Html,
}

/// One rendered line's source-map region: `(start column, end column, source)`.
pub type SourceMapRegion = (usize, usize, CoreIrValue);

/// A pretty-printer document.
#[derive(Clone)]
pub struct Doc {
    node: Arc<DocNode>,
}

#[derive(Clone)]
enum DocNode {
    Nil,
    Text {
        text: String,
        annotation: Option<String>,
        anchor: Option<String>,
        href: Option<String>,
    },
    Concat(Vec<Doc>),
    Break {
        text: String,
    },
    Group(Doc),
    Nest {
        n: i64,
        child: Doc,
    },
    SourceMap {
        child: Doc,
        source: CoreIrValue,
    },
    Color {
        child: Doc,
        foreground: Option<Color>,
        background: Option<Color>,
        intensity: Option<Intensity>,
    },
}

impl Doc {
    /// Source `num_annotations`.
    pub fn num_annotations(&self) -> usize {
        match &*self.node {
            DocNode::Nil | DocNode::Break { .. } => 0,
            DocNode::Text { annotation, .. } => usize::from(annotation.is_some()),
            DocNode::Concat(children) => children.iter().map(Doc::num_annotations).sum(),
            DocNode::Group(child)
            | DocNode::Nest { child, .. }
            | DocNode::SourceMap { child, .. }
            | DocNode::Color { child, .. } => child.num_annotations(),
        }
    }

    /// Source `Doc.__add__`.
    pub fn add(&self, other: &Doc) -> Doc {
        concat(vec![self.clone(), other.clone()])
    }

    /// Source `_pretty_printer.Doc._format`.
    pub fn _format(
        &self,
        width: i64,
        use_color: bool,
        output_format: OutputFormat,
        separable_lines: bool,
        annotation_prefix: &str,
        source_map: Option<&mut Vec<Vec<SourceMapRegion>>>,
    ) -> String {
        format_doc(
            self,
            width,
            use_color,
            output_format,
            separable_lines,
            annotation_prefix,
            source_map,
        )
    }

    /// Source `Doc.__repr__`.
    pub fn repr(&self) -> String {
        match &*self.node {
            DocNode::Nil => "nil".to_owned(),
            DocNode::Text {
                text,
                annotation,
                anchor,
                href,
            } => {
                let mut result = format!("text(\"{text}\"");
                if let Some(annotation) = annotation {
                    result.push_str(&format!(", annotation=\"{annotation}\""));
                }
                if let Some(anchor) = anchor {
                    result.push_str(&format!(", anchor=\"{anchor}\""));
                }
                if let Some(href) = href {
                    result.push_str(&format!(", href=\"{href}\""));
                }
                result.push(')');
                result
            }
            DocNode::Concat(children) => {
                let parts: Vec<String> = children.iter().map(Doc::repr).collect();
                format!("concat({})", parts.join(", "))
            }
            DocNode::Break { text } => format!("break(\"{text}\")"),
            DocNode::Group(child) => format!("group({})", child.repr()),
            DocNode::Nest { n, child } => format!("nest({n}, {})", child.repr()),
            DocNode::SourceMap { child, source } => {
                format!("source({}, {})", child.repr(), source_repr(source))
            }
            DocNode::Color {
                child,
                foreground,
                background,
                intensity,
            } => {
                let foreground =
                    foreground.map_or_else(|| "None".to_owned(), |c| c.name().to_owned());
                let background =
                    background.map_or_else(|| "None".to_owned(), |c| c.name().to_owned());
                let intensity =
                    intensity.map_or_else(|| "None".to_owned(), |i| i.name().to_owned());
                format!(
                    "color({}, {foreground}, {background}, {intensity})",
                    child.repr()
                )
            }
        }
    }
}

/// Source `repr(source)`: the source object's Python repr; the port renders the
/// common string case and an opaque placeholder otherwise.
fn source_repr(source: &CoreIrValue) -> String {
    if let Some(text) = (&**source as &dyn std::any::Any).downcast_ref::<String>() {
        return format!("'{text}'");
    }
    "<source>".to_owned()
}

/// Source `nil()`.
pub fn nil() -> Doc {
    Doc {
        node: Arc::new(DocNode::Nil),
    }
}

/// Source `text(...)`.
pub fn text(
    text: impl Into<String>,
    annotation: Option<String>,
    anchor: Option<String>,
    href: Option<String>,
) -> Doc {
    Doc {
        node: Arc::new(DocNode::Text {
            text: text.into(),
            annotation,
            anchor,
            href,
        }),
    }
}

/// Source `concat(...)`.
pub fn concat(children: Vec<Doc>) -> Doc {
    Doc {
        node: Arc::new(DocNode::Concat(children)),
    }
}

/// Source `brk(...)`.
pub fn brk(text: impl Into<String>) -> Doc {
    Doc {
        node: Arc::new(DocNode::Break { text: text.into() }),
    }
}

/// Source `group(...)`.
pub fn group(doc: Doc) -> Doc {
    Doc {
        node: Arc::new(DocNode::Group(doc)),
    }
}

/// Source `nest(n, doc)`.
pub fn nest(n: i64, doc: Doc) -> Doc {
    Doc {
        node: Arc::new(DocNode::Nest { n, child: doc }),
    }
}

/// Source `color(...)`.
pub fn color(
    child: Doc,
    foreground: Option<Color>,
    background: Option<Color>,
    intensity: Option<Intensity>,
) -> Doc {
    Doc {
        node: Arc::new(DocNode::Color {
            child,
            foreground,
            background,
            intensity,
        }),
    }
}

/// Source `source_map(doc, source)`.
pub fn source_map(doc: Doc, source: CoreIrValue) -> Doc {
    Doc {
        node: Arc::new(DocNode::SourceMap { child: doc, source }),
    }
}

/// Source `join(sep, docs)`.
#[allow(dead_code)]
pub fn join(sep: Doc, docs: Vec<Doc>) -> Doc {
    if docs.is_empty() {
        return nil();
    }
    if docs.len() == 1 {
        return docs.into_iter().next().expect("length checked");
    }
    let mut children = Vec::with_capacity(docs.len() * 2 - 1);
    let mut iter = docs.into_iter();
    children.push(iter.next().expect("length checked"));
    for doc in iter {
        children.push(sep.clone());
        children.push(doc);
    }
    concat(children)
}

/// Source `type_annotation`.
#[allow(dead_code)]
pub fn type_annotation(doc: Doc) -> Doc {
    color(doc, Some(Color::Magenta), None, Some(Intensity::Normal))
}

/// Source `keyword`.
#[allow(dead_code)]
pub fn keyword(doc: Doc) -> Doc {
    color(doc, Some(Color::Blue), None, Some(Intensity::Bright))
}

/// Source `CAN_USE_COLOR`: the source probes IPython or `sys.stdout.isatty()`.
///
/// A Rust binary has no IPython shell, so the port keeps only the terminal
/// branch of the source check.
#[allow(dead_code)]
pub fn can_use_color() -> bool {
    use std::io::IsTerminal;
    std::io::stdout().is_terminal()
}

/// The source's terminal branch, exposed for deterministic tests.
#[allow(dead_code)]
pub const fn can_use_color_for(is_terminal: bool) -> bool {
    is_terminal
}

/// Source `Doc.__str__`/`Doc.format` with the source defaults.
pub fn format_str(doc: &Doc) -> String {
    format_doc(doc, 80, false, OutputFormat::Text, false, " # ", None)
}

impl std::fmt::Display for Doc {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&format_str(self))
    }
}

impl std::fmt::Debug for Doc {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.repr())
    }
}

// ---------------------------------------------------------------------------
// Fits & Sparse
// ---------------------------------------------------------------------------

fn fits(doc: &Doc, width: i64) -> bool {
    let mut width = width;
    let mut agenda = vec![doc];
    while width >= 0 && !agenda.is_empty() {
        let doc = agenda.pop().expect("non-empty");
        match &*doc.node {
            DocNode::Nil => {}
            DocNode::Text { text, .. } | DocNode::Break { text } => {
                width -= text.len() as i64;
            }
            DocNode::Concat(children) => {
                for child in children.iter().rev() {
                    agenda.push(child);
                }
            }
            DocNode::Group(child)
            | DocNode::Nest { child, .. }
            | DocNode::SourceMap { child, .. }
            | DocNode::Color { child, .. } => agenda.push(child),
        }
    }
    width >= 0
}

/// Source `Sparse`: whether the doc has no break between annotations.
fn sparse(doc: &Doc) -> bool {
    if doc.num_annotations() == 0 {
        return true;
    }
    let mut agenda = vec![doc];
    let mut num_annotations: i64 = 0;
    let mut seen_break = false;
    while let Some(doc) = agenda.pop() {
        match &*doc.node {
            DocNode::Nil => {}
            DocNode::Text { annotation, .. } => {
                if annotation.is_some() {
                    if num_annotations >= 1 && seen_break {
                        return false;
                    }
                    num_annotations -= 1;
                }
            }
            DocNode::Concat(children) => {
                for child in children.iter().rev() {
                    agenda.push(child);
                }
            }
            DocNode::Break { .. } => {
                seen_break = true;
            }
            DocNode::Group(child)
            | DocNode::Nest { child, .. }
            | DocNode::SourceMap { child, .. }
            | DocNode::Color { child, .. } => agenda.push(child),
        }
    }
    true
}

// ---------------------------------------------------------------------------
// Formatting state
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct ColorState {
    foreground: Color,
    background: Color,
    intensity: Intensity,
}

const DEFAULT_COLORS: ColorState = ColorState {
    foreground: Color::Reset,
    background: Color::Reset,
    intensity: Intensity::Normal,
};

const ANNOTATION_COLORS: ColorState = ColorState {
    foreground: Color::Reset,
    background: Color::Reset,
    intensity: Intensity::Dim,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum BreakMode {
    Flat,
    Break,
}

struct Agendum<'a> {
    indent: i64,
    mode: BreakMode,
    doc: &'a Doc,
    color: ColorState,
    source: Option<CoreIrValue>,
}

struct Line {
    text: String,
    width: i64,
    annotations: Vec<String>,
}

struct FormatState<'d, 's> {
    width: i64,
    agenda: Vec<Agendum<'d>>,
    line_text: String,
    k: i64,
    line_annotations: Vec<String>,
    color: Option<ColorState>,
    source_map: Option<&'s mut Vec<Vec<SourceMapRegion>>>,
    line_source_map: Vec<SourceMapRegion>,
    source_start: i64,
    source: Option<CoreIrValue>,
    lines: Vec<Line>,
    output_format: OutputFormat,
    separable_lines: bool,
}

fn escape_html(out: &mut String, data: &str) {
    for ch in data.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            other => out.push(other),
        }
    }
}

fn html_span_opening_tag(state: ColorState) -> String {
    if state == DEFAULT_COLORS {
        return String::new();
    }
    let mut classes: Vec<String> = Vec::new();
    if state.foreground != Color::Reset {
        classes.push(format!("ansi-fg-{}", state.foreground.code()));
    }
    if state.background != Color::Reset {
        classes.push(format!("ansi-bg-{}", state.background.code() as u16 + 10));
    }
    if state.intensity != Intensity::Normal {
        classes.push(format!("ansi-intensity-{}", state.intensity.code()));
    }
    format!("<span class=\"{}\">", classes.join(" "))
}

fn update_color_ansi(state: &mut Option<ColorState>, update: ColorState) -> String {
    let Some(current) = *state else {
        return String::new();
    };
    if current == update {
        return String::new();
    }
    let mut codes: Vec<String> = Vec::new();
    if current.foreground != update.foreground {
        codes.push(update.foreground.code().to_string());
    }
    if current.background != update.background {
        codes.push((update.background.code() as u16 + 10).to_string());
    }
    if current.intensity != update.intensity {
        codes.push(update.intensity.code().to_string());
    }
    *state = Some(update);
    format!("\x1b[{}m", codes.join(";"))
}

fn update_color_html(state: &mut Option<ColorState>, update: ColorState) -> String {
    let Some(current) = *state else {
        return String::new();
    };
    if current == update {
        return String::new();
    }
    let mut result = String::new();
    if current != DEFAULT_COLORS {
        result.push_str("</span>");
    }
    if update != DEFAULT_COLORS {
        result.push_str(&html_span_opening_tag(update));
    }
    *state = Some(update);
    result
}

fn update_color(
    state: &mut Option<ColorState>,
    format: OutputFormat,
    update: ColorState,
) -> String {
    match format {
        OutputFormat::Html => update_color_html(state, update),
        OutputFormat::Text => update_color_ansi(state, update),
    }
}

fn end_line(state: &mut FormatState<'_, '_>, next_indent: i64) {
    if state.source_map.is_some() {
        // Source-map boundaries must not fall inside a color region.
        let reset = update_color(&mut state.color, state.output_format, DEFAULT_COLORS);
        state.line_text.push_str(&reset);
        let pos = state.line_text.len() as i64;
        if state.source_start != pos
            && let Some(source) = state.source.clone()
        {
            state
                .line_source_map
                .push((state.source_start as usize, pos as usize, source));
        }
        if let Some(source_map) = state.source_map.as_deref_mut() {
            source_map.push(std::mem::take(&mut state.line_source_map));
        }
        state.source_start = next_indent;
    }

    if state.separable_lines || !state.line_annotations.is_empty() {
        let reset = update_color(&mut state.color, state.output_format, DEFAULT_COLORS);
        state.line_text.push_str(&reset);
    }

    state.lines.push(Line {
        text: std::mem::take(&mut state.line_text),
        width: state.k,
        annotations: std::mem::take(&mut state.line_annotations),
    });
}

fn same_source(a: &Option<CoreIrValue>, b: &Option<CoreIrValue>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(a), Some(b)) => Arc::ptr_eq(a, b),
        _ => false,
    }
}

/// Source `Doc._format` / `format`.
pub fn format_doc(
    doc: &Doc,
    width: i64,
    use_color: bool,
    output_format: OutputFormat,
    separable_lines: bool,
    annotation_prefix: &str,
    source_map: Option<&mut Vec<Vec<SourceMapRegion>>>,
) -> String {
    let mut state = FormatState {
        width,
        agenda: Vec::new(),
        line_text: String::new(),
        k: 0,
        line_annotations: Vec::new(),
        color: if use_color {
            Some(DEFAULT_COLORS)
        } else {
            None
        },
        source_map,
        line_source_map: Vec::new(),
        source_start: 0,
        source: None,
        lines: Vec::new(),
        output_format,
        separable_lines,
    };
    state.agenda.push(Agendum {
        indent: 0,
        mode: BreakMode::Break,
        doc,
        color: DEFAULT_COLORS,
        source: None,
    });

    while let Some(agendum) = state.agenda.pop() {
        if state.source_map.is_some() && !same_source(&agendum.source, &state.source) {
            // Transition back to default before recording the position.
            let reset = update_color(&mut state.color, state.output_format, DEFAULT_COLORS);
            state.line_text.push_str(&reset);
            let pos = state.line_text.len() as i64;
            if state.source_start != pos
                && let Some(source) = state.source.clone()
            {
                state
                    .line_source_map
                    .push((state.source_start as usize, pos as usize, source));
            }
            state.source = agendum.source.clone();
            state.source_start = pos;
        }
        format_node(&agendum, &mut state);
    }

    end_line(&mut state, 0);

    let max_width = state.lines.iter().map(|line| line.width).max().unwrap_or(0);
    let mut out = String::new();
    for (index, line) in state.lines.iter().enumerate() {
        if index > 0 {
            out.push('\n');
        }
        out.push_str(&line.text);
        for (annotation_index, annotation) in line.annotations.iter().enumerate() {
            if annotation_index > 0 {
                out.push('\n');
            }
            if use_color {
                let update = update_color(&mut state.color, state.output_format, ANNOTATION_COLORS);
                out.push_str(&update);
            }
            let padding = if annotation_index == 0 {
                max_width - line.width
            } else {
                max_width
            };
            out.push_str(&" ".repeat(padding.max(0) as usize));
            out.push_str(annotation_prefix);
            out.push_str(annotation);
            if use_color {
                let reset = update_color(&mut state.color, state.output_format, DEFAULT_COLORS);
                out.push_str(&reset);
            }
        }
    }
    if use_color {
        let reset = update_color(&mut state.color, state.output_format, DEFAULT_COLORS);
        out.push_str(&reset);
    }
    out
}

fn format_node<'a>(agendum: &Agendum<'a>, state: &mut FormatState<'a, '_>) {
    match &*agendum.doc.node {
        DocNode::Nil => {}
        DocNode::Text {
            text,
            annotation,
            anchor,
            href,
        } => {
            let update = update_color(&mut state.color, state.output_format, agendum.color);
            state.line_text.push_str(&update);
            let has_link =
                (anchor.is_some() || href.is_some()) && state.output_format == OutputFormat::Html;
            if has_link {
                state.line_text.push_str("<a");
                if let Some(anchor) = anchor {
                    state.line_text.push_str(&format!(" id=\"{anchor}\""));
                }
                if let Some(href) = href {
                    state.line_text.push_str(&format!(" href=\"{href}\""));
                }
                state.line_text.push('>');
            }
            if state.output_format == OutputFormat::Html {
                escape_html(&mut state.line_text, text);
            } else {
                state.line_text.push_str(text);
            }
            if has_link {
                state.line_text.push_str("</a>");
            }
            if let Some(annotation) = annotation {
                state.line_annotations.push(annotation.clone());
            }
            state.k += text.len() as i64;
        }
        DocNode::Concat(children) => {
            let source = state.source.clone();
            for child in children.iter().rev() {
                state.agenda.push(Agendum {
                    indent: agendum.indent,
                    mode: agendum.mode,
                    doc: child,
                    color: agendum.color,
                    source: source.clone(),
                });
            }
        }
        DocNode::Break { text } => {
            if agendum.mode == BreakMode::Break {
                end_line(state, agendum.indent);
                state.line_text = " ".repeat(agendum.indent.max(0) as usize);
                state.line_annotations.clear();
                state.k = agendum.indent;
            } else {
                let update = update_color(&mut state.color, state.output_format, agendum.color);
                state.line_text.push_str(&update);
                if state.output_format == OutputFormat::Html {
                    escape_html(&mut state.line_text, text);
                } else {
                    state.line_text.push_str(text);
                }
                state.k += text.len() as i64;
            }
        }
        DocNode::Group(child) => {
            // Lindig passes the remainder of the document to `fits`; the source
            // only checks whether the current group fits.
            let fits_group = fits(agendum.doc, state.width - state.k) && sparse(agendum.doc);
            state.agenda.push(Agendum {
                indent: agendum.indent,
                mode: if fits_group {
                    BreakMode::Flat
                } else {
                    BreakMode::Break
                },
                doc: child,
                color: agendum.color,
                source: state.source.clone(),
            });
        }
        DocNode::Nest { n, child } => {
            state.agenda.push(Agendum {
                indent: agendum.indent + n,
                mode: agendum.mode,
                doc: child,
                color: agendum.color,
                source: state.source.clone(),
            });
        }
        DocNode::SourceMap { child, source } => {
            state.agenda.push(Agendum {
                indent: agendum.indent,
                mode: agendum.mode,
                doc: child,
                color: agendum.color,
                source: Some(source.clone()),
            });
        }
        DocNode::Color {
            child,
            foreground,
            background,
            intensity,
        } => {
            let mut color = agendum.color;
            if let Some(foreground) = foreground {
                color.foreground = *foreground;
            }
            if let Some(background) = background {
                color.background = *background;
            }
            if let Some(intensity) = intensity {
                color.intensity = *intensity;
            }
            state.agenda.push(Agendum {
                indent: agendum.indent,
                mode: agendum.mode,
                doc: child,
                color,
                source: state.source.clone(),
            });
        }
    }
}
