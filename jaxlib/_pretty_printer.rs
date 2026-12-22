//! Python-free facade for `jaxlib._pretty_printer`.
//!
//! The document engine is shared with `jax._src.pretty_printer`; this module
//! only exposes the generated `jaxlib` surface and keeps the native C++
//! implementation out of the Rust port.

mod core {
    use std::any::Any;
    use std::sync::Arc;

    pub type CoreIrValue = Arc<dyn Any + Send + Sync>;
}

#[path = "../src/_src/pretty_printer.rs"]
mod engine;

pub use engine::{Color, Doc, Intensity, OutputFormat, SourceMapRegion};
pub use engine::{brk, color, concat, group, nest, nil, source_map, text};

/// Generated extension subclasses share the same immutable document handle.
pub type NilDoc = Doc;
pub type TextDoc = Doc;
pub type ConcatDoc = Doc;
pub type BreakDoc = Doc;
pub type GroupDoc = Doc;
pub type NestDoc = Doc;
pub type SourceMapDoc = Doc;
pub type ColorDoc = Doc;
