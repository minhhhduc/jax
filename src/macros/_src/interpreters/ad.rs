//! Function-like macro facades for `jax._src.interpreters.ad`.

#[macro_export]
macro_rules! ad_jvp {
    ($fun:expr, $parent:expr, $primals:expr, $tangents:expr, $inst:expr, $prov:expr $(,)?) => {{ $crate::_src::interpreters::ad::jvp($fun, $parent, $primals, $tangents, $inst, $prov) }};
}

#[macro_export]
macro_rules! ad_jvp_jaxpr {
    ($jaxpr:expr, $nz:expr, $inst:expr, $prov:expr $(,)?) => {{ $crate::_src::interpreters::ad::jvp_jaxpr($jaxpr, $nz, $inst, $prov) }};
}

#[macro_export]
macro_rules! ad_linearize_jaxpr {
    ($jaxpr:expr, $nz:expr, $inst:expr, $allow_fwds:expr, $is_vjp:expr, $prov:expr $(,)?) => {{
        $crate::_src::interpreters::ad::linearize_jaxpr(
            $jaxpr,
            $nz,
            $inst,
            $allow_fwds,
            $is_vjp,
            $prov,
        )
    }};
}

#[macro_export]
macro_rules! ad_backward_pass {
    ($jaxpr:expr, $stack:expr, $consts:expr, $primals:expr, $cts:expr, $prov:expr $(,)?) => {{
        $crate::_src::interpreters::ad::backward_pass(
            $jaxpr, $stack, $consts, $primals, $cts, $prov,
        )
    }};
}

#[macro_export]
macro_rules! ad_rearrange_binders {
    ($jaxpr:expr, $pi:expr, $ti:expr, $po:expr, $to:expr, $rt:expr $(,)?) => {{ $crate::_src::interpreters::ad::rearrange_binders($jaxpr, $pi, $ti, $po, $to, $rt) }};
}

pub use crate::{
    ad_backward_pass as backward_pass, ad_jvp as jvp, ad_jvp_jaxpr as jvp_jaxpr,
    ad_linearize_jaxpr as linearize_jaxpr, ad_rearrange_binders as rearrange_binders,
};
