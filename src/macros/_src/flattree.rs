//! Macro facades for `jax::_src::flattree`.

#[macro_export]
macro_rules! flattree_pack_tuple {
    ($elts:expr $(,)?) => {{ $crate::_src::flattree::pack_tuple($elts) }};
}

#[macro_export]
macro_rules! flattree_pack_dict {
    ($entries:expr $(,)?) => {{ $crate::_src::flattree::pack_dict($entries) }};
}

#[macro_export]
macro_rules! flattree_flatten_list {
    ($xs:expr $(,)?) => {{ $crate::_src::flattree::flatten_list($xs) }};
}

#[macro_export]
macro_rules! flattree_nones {
    ($n:expr $(,)?) => {{ $crate::_src::flattree::nones($n) }};
}

#[macro_export]
macro_rules! flattree_statics_mask {
    ($num_args:expr, $kwarg_keys:expr, $static_argnums:expr, $static_argnames:expr $(,)?) => {{
        $crate::_src::flattree::statics_mask(
            $num_args,
            $kwarg_keys,
            $static_argnums,
            $static_argnames,
        )
    }};
}

#[macro_export]
macro_rules! flattree_treedef_to_ft {
    ($treedef:expr $(,)?) => {{ $crate::_src::flattree::treedef_to_ft($treedef) }};
}

pub use crate::{
    flattree_flatten_list as flatten_list, flattree_nones as nones,
    flattree_pack_dict as pack_dict, flattree_pack_tuple as pack_tuple,
    flattree_statics_mask as statics_mask, flattree_treedef_to_ft as treedef_to_ft,
};
