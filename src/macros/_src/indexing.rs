//! Function-like macro facades for `jax._src.indexing`.

#[macro_export]
macro_rules! dslice {
    ($start:expr $(,)?) => {{ $crate::_src::indexing::dslice($start, None, None) }};
    ($start:expr, $size:expr $(,)?) => {{ $crate::_src::indexing::dslice($start, $size, None) }};
    ($start:expr, $size:expr, $stride:expr $(,)?) => {{ $crate::_src::indexing::dslice($start, $size, $stride) }};
}

#[macro_export]
macro_rules! ds {
    ($($arg:expr),* $(,)?) => {{
        $crate::dslice!($($arg),*)
    }};
}

#[macro_export]
macro_rules! slice_from_slice {
    ($slc:expr, $size:expr $(,)?) => {{ $crate::_src::indexing::Slice::from_slice($slc, $size) }};
}

pub use crate::{ds, dslice, slice_from_slice};
