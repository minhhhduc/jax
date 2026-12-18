//! Port of `jax/_src/layout.py` (`Layout`, `LayoutMode`, `AUTO_LAYOUT`,
//! and thread-local `use_layout_mode`).

use std::cell::Cell;
use std::fmt;

/// Sentinel representing automatic device layout selection (source `AutoLayout`).
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct AutoLayoutSingleton;

impl fmt::Display for AutoLayoutSingleton {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("AutoLayout")
    }
}

/// Canonical automatic-layout sentinel (source `AutoLayout`).
pub const AUTO_LAYOUT: AutoLayoutSingleton = AutoLayoutSingleton;

/// Source `LayoutMode` enum.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub enum LayoutMode {
    #[default]
    Auto,
    Jax,
    PallasTpu,
    PallasGpu,
}

thread_local! {
    static LAYOUT_MODE: Cell<LayoutMode> = const { Cell::new(LayoutMode::Auto) };
}

/// Return the current thread's active [`LayoutMode`] (source `get_layout_mode`).
pub fn get_layout_mode() -> LayoutMode {
    LAYOUT_MODE.with(Cell::get)
}

/// Run `f` with the thread-local [`LayoutMode`] temporarily set to `mode`
/// (source `use_layout_mode`).
pub fn use_layout_mode<R>(mode: LayoutMode, f: impl FnOnce() -> R) -> R {
    let prev = LAYOUT_MODE.with(|cell| cell.replace(mode));
    let out = f();
    LAYOUT_MODE.with(|cell| cell.set(prev));
    out
}

/// Memory layout specification matching `jax._src.layout.Layout`.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct Layout {
    pub major_to_minor: Vec<usize>,
    pub tiling: Option<Vec<Vec<usize>>>,
    pub sub_byte_element_size_in_bits: usize,
}

impl Layout {
    /// Construct a new [`Layout`] from `major_to_minor` axis order.
    pub fn new(
        major_to_minor: Vec<usize>,
        tiling: Option<Vec<Vec<usize>>>,
        sub_byte_element_size_in_bits: usize,
    ) -> Self {
        Self {
            major_to_minor,
            tiling,
            sub_byte_element_size_in_bits,
        }
    }

    /// Construct a standard C-order (row-major) layout for `rank` dimensions.
    pub fn row_major(rank: usize) -> Self {
        Self {
            major_to_minor: (0..rank).collect(),
            tiling: None,
            sub_byte_element_size_in_bits: 0,
        }
    }

    /// Convert an XLA `minor_to_major` order into a JAX [`Layout`].
    pub fn from_minor_to_major(
        minor_to_major: &[usize],
        tiling: Option<Vec<Vec<usize>>>,
        sub_byte_element_size_in_bits: usize,
    ) -> Self {
        Self {
            major_to_minor: minor_to_major.iter().copied().rev().collect(),
            tiling,
            sub_byte_element_size_in_bits,
        }
    }

    /// Return the corresponding XLA `minor_to_major` order.
    pub fn minor_to_major(&self) -> Vec<usize> {
        self.major_to_minor.iter().copied().rev().collect()
    }
}

/// Combined layout and sharding format descriptor (source `Format`).
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct Format<S> {
    pub layout: Option<Layout>,
    pub sharding: Option<S>,
}

impl<S> Format<S> {
    pub fn new(layout: Option<Layout>, sharding: Option<S>) -> Self {
        Self { layout, sharding }
    }
}
