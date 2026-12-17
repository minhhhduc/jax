//! Function-like macro facades for `jax._src.ad_util`.

#[macro_export]
macro_rules! ad_util_instantiate {
    ($z:expr, $provider:expr $(,)?) => {{ $crate::_src::ad_util::instantiate($z, $provider) }};
}

#[macro_export]
macro_rules! ad_util_add_abstract {
    ($x:expr, $y:expr $(,)?) => {{ $crate::_src::ad_util::add_abstract($x, $y) }};
}

#[macro_export]
macro_rules! ad_util_p2tz {
    ($val:expr, $provider:expr $(,)?) => {{ $crate::_src::ad_util::p2tz($val, $provider) }};
}

#[macro_export]
macro_rules! ad_util_p2cz {
    ($val:expr, $provider:expr $(,)?) => {{ $crate::_src::ad_util::p2cz($val, $provider) }};
}

#[macro_export]
macro_rules! ad_util_zero_from_primal {
    ($val:expr, $symbolic_zeros:expr, $provider:expr $(,)?) => {{ $crate::_src::ad_util::zero_from_primal($val, $symbolic_zeros, $provider) }};
}

#[macro_export]
macro_rules! ad_util_a2tz {
    ($aval:expr $(,)?) => {{ $crate::_src::ad_util::a2tz($aval) }};
}

#[macro_export]
macro_rules! ad_util_zeros_like_aval {
    ($aval:expr, $provider:expr $(,)?) => {{ $crate::_src::ad_util::zeros_like_aval($aval, $provider) }};
}

#[macro_export]
macro_rules! ad_util_replace_internal_symbolic_zeros {
    ($x:expr $(,)?) => {{ $crate::_src::ad_util::replace_internal_symbolic_zeros($x) }};
}

#[macro_export]
macro_rules! ad_util_replace_rule_output_symbolic_zeros {
    ($x:expr $(,)?) => {{ $crate::_src::ad_util::replace_rule_output_symbolic_zeros($x) }};
}

pub use crate::{
    ad_util_a2tz as a2tz, ad_util_add_abstract as add_abstract, ad_util_instantiate as instantiate,
    ad_util_p2cz as p2cz, ad_util_p2tz as p2tz,
    ad_util_replace_internal_symbolic_zeros as replace_internal_symbolic_zeros,
    ad_util_replace_rule_output_symbolic_zeros as replace_rule_output_symbolic_zeros,
    ad_util_zero_from_primal as zero_from_primal, ad_util_zeros_like_aval as zeros_like_aval,
};
