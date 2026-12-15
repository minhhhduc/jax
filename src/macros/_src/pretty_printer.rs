//! Function-like macro facades for `jax._src.pretty_printer`.

#[macro_export]
macro_rules! pp_nil {
    () => {{ $crate::_src::pretty_printer::nil() }};
}

#[macro_export]
macro_rules! pp_text {
    ($text:expr $(,)?) => {{ $crate::_src::pretty_printer::text($text, None, None, None) }};
    ($text:expr, $annotation:expr $(,)?) => {{ $crate::_src::pretty_printer::text($text, $annotation, None, None) }};
    ($text:expr, $annotation:expr, $anchor:expr, $href:expr $(,)?) => {{ $crate::_src::pretty_printer::text($text, $annotation, $anchor, $href) }};
}

#[macro_export]
macro_rules! pp_concat {
    ($($doc:expr),* $(,)?) => {{
        $crate::_src::pretty_printer::concat(vec![$($doc),*])
    }};
}

#[macro_export]
macro_rules! pp_brk {
    () => {{ $crate::_src::pretty_printer::brk(" ") }};
    ($text:expr $(,)?) => {{ $crate::_src::pretty_printer::brk($text) }};
}

#[macro_export]
macro_rules! pp_group {
    ($doc:expr $(,)?) => {{ $crate::_src::pretty_printer::group($doc) }};
}

#[macro_export]
macro_rules! pp_nest {
    ($n:expr, $doc:expr $(,)?) => {{ $crate::_src::pretty_printer::nest($n, $doc) }};
}

#[macro_export]
macro_rules! pp_color {
    ($doc:expr $(,)?) => {{ $crate::_src::pretty_printer::color($doc, None, None, None) }};
    ($doc:expr, $foreground:expr $(,)?) => {{ $crate::_src::pretty_printer::color($doc, $foreground, None, None) }};
    ($doc:expr, $foreground:expr, $background:expr, $intensity:expr $(,)?) => {{ $crate::_src::pretty_printer::color($doc, $foreground, $background, $intensity) }};
}

#[macro_export]
macro_rules! pp_source_map {
    ($doc:expr, $source:expr $(,)?) => {{ $crate::_src::pretty_printer::source_map($doc, $source) }};
}

#[macro_export]
macro_rules! pp_join {
    ($sep:expr, $docs:expr $(,)?) => {{ $crate::_src::pretty_printer::join($sep, $docs) }};
}

pub use crate::{
    pp_brk as brk, pp_color as color, pp_concat as concat, pp_group as group, pp_join as join,
    pp_nest as nest, pp_nil as nil, pp_source_map as source_map, pp_text as text,
};
