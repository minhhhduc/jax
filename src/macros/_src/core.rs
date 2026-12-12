//! Function-like macro facades for the bounded core shape/memory helpers.
//!
//! Each form forwards directly to the canonical function. The expression is
//! written once in the expansion, so providers with observable accessors keep
//! the source evaluation count and order.

#[macro_export]
macro_rules! gensym {
    () => {{ $crate::_src::core::gensym() }};
}

#[macro_export]
macro_rules! is_symbolic_dim {
    ($value:expr $(,)?) => {{ $crate::_src::core::is_symbolic_dim($value) }};
}

#[macro_export]
macro_rules! is_constant_dim {
    ($value:expr $(,)?) => {{ $crate::_src::core::is_constant_dim($value) }};
}

#[macro_export]
macro_rules! is_dim {
    ($value:expr $(,)?) => {{ $crate::_src::core::is_dim($value) }};
}

#[macro_export]
macro_rules! canonicalize_shape {
    ($shape:expr, $context:expr $(,)?) => {{ $crate::_src::core::canonicalize_shape($shape, $context) }};
}

#[macro_export]
macro_rules! canonicalize_dim {
    ($dimension:expr, $context:expr $(,)?) => {{ $crate::_src::core::canonicalize_dim($dimension, $context) }};
}

#[macro_export]
macro_rules! mem_kind_to_space {
    ($kind:expr $(,)?) => {{ $crate::_src::core::mem_kind_to_space($kind) }};
}

#[macro_export]
macro_rules! mem_space_to_kind {
    ($space:expr $(,)?) => {{ $crate::_src::core::mem_space_to_kind($space) }};
}

#[macro_export]
macro_rules! last_used {
    ($jaxpr:expr $(,)?) => {{ $crate::_src::core::last_used($jaxpr) }};
}

pub use crate::{
    canonicalize_dim, canonicalize_shape, gensym, is_constant_dim, is_dim, is_symbolic_dim,
    last_used, mem_kind_to_space, mem_space_to_kind,
};
