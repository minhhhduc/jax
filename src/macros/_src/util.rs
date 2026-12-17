//! Function-like macro forwards for the bounded sequence helpers.
//!
//! Each argument appears exactly once in the forwarded call.  The canonical
//! implementation remains in [`jax::_src::util`], so the function and bang
//! forms have one validation and evaluation path.

#[macro_export]
macro_rules! either_left {
    ($value:expr $(,)?) => {{ $crate::_src::util::either_left($value) }};
}

#[macro_export]
macro_rules! either_right {
    ($value:expr $(,)?) => {{ $crate::_src::util::either_right($value) }};
}

#[macro_export]
macro_rules! immutable {
    ($value:expr $(,)?) => {{ $crate::_src::util::immutable($value) }};
}

#[macro_export]
macro_rules! unhashable {
    ($value:expr $(,)?) => {{ $crate::_src::util::unhashable($value) }};
}

#[macro_export]
macro_rules! hashable {
    ($value:expr $(,)?) => {{ $crate::_src::util::hashable($value) }};
}

#[macro_export]
macro_rules! hashable_wrapper {
    ($value:expr $(,)?) => {{ $crate::_src::util::hashable_wrapper($value) }};
}

#[macro_export]
macro_rules! hashable_function {
    ($f:expr, $closure:expr $(,)?) => {{ $crate::_src::util::hashable_function($f, $closure) }};
}

#[macro_export]
macro_rules! hashable_partial {
    ($f:expr, $args:expr, $kwargs:expr $(,)?) => {{ $crate::_src::util::hashable_partial($f, $args, $kwargs) }};
}

#[macro_export]
macro_rules! distributed_debug_log {
    ($config:expr, $pairs:expr $(,)?) => {{
        let config = $config;
        $crate::_src::util::distributed_debug_log(&config, $pairs)
    }};
}

#[macro_export]
macro_rules! test_event {
    ($name:expr $(,)?) => {{ $crate::_src::util::test_event($name) }};
    ($name:expr, $($arg:expr),+ $(,)?) => {{
        let name = $name;
        let args: Vec<$crate::_src::core::CoreIrValue> = vec![$($arg),+];
        $crate::_src::util::test_event_with_args(name, args)
    }};
}

#[macro_export]
macro_rules! set_test_event_listener {
    ($listener:expr $(,)?) => {{ $crate::_src::util::set_test_event_listener($listener) }};
}

#[macro_export]
macro_rules! _original_func {
    ($callable:expr $(,)?) => {{ $crate::_src::util::_original_func($callable) }};
}

#[macro_export]
macro_rules! pprint_bytes {
    ($num_bytes:expr $(,)?) => {{ $crate::_src::util::pprint_bytes($num_bytes) }};
}

#[macro_export]
macro_rules! wrap_name {
    ($transform_name:expr, $name:expr $(,)?) => {{ $crate::_src::util::wrap_name($transform_name, $name) }};
}

#[macro_export]
macro_rules! fun_name {
    ($fun:expr $(,)?) => {{ $crate::_src::util::fun_name($fun, "<unnamed function>") }};
    ($fun:expr, $default_name:expr $(,)?) => {{ $crate::_src::util::fun_name($fun, $default_name) }};
}

#[macro_export]
macro_rules! fun_qual_name {
    ($fun:expr $(,)?) => {{ $crate::_src::util::fun_qual_name($fun) }};
}

#[macro_export]
macro_rules! wraps {
    ($wrapped:expr, $namestr:expr, $docstr:expr, $kwargs:expr $(,)?) => {{ $crate::_src::util::wraps($wrapped, $namestr, $docstr, $kwargs) }};
}

#[macro_export]
macro_rules! set_module {
    ($module:expr $(,)?) => {{ $crate::_src::util::set_module($module) }};
}

#[macro_export]
macro_rules! maybe_named_axis {
    ($axis:expr, $if_pos:expr, $if_named:expr $(,)?) => {{ $crate::_src::util::maybe_named_axis($axis, $if_pos, $if_named) }};
}

#[macro_export]
macro_rules! moveaxis {
    ($x:expr, $src:expr, $dst:expr $(,)?) => {{
        let x = $x;
        let src = $src;
        let dst = $dst;
        $crate::_src::util::moveaxis(x, src, dst)
    }};
}

#[macro_export]
macro_rules! canonicalize_axis {
    ($axis:expr, $num_dims:expr $(,)?) => {{ $crate::_src::util::canonicalize_axis($axis, $num_dims) }};
}

#[macro_export]
macro_rules! canonicalize_axis_tuple {
    ($axis:expr, $ndim:expr $(,)?) => {{ $crate::_src::util::canonicalize_axis_tuple($axis, $ndim) }};
    ($axis:expr, $ndim:expr, $allow_duplicate:expr $(,)?) => {{ $crate::_src::util::canonicalize_axis_tuple_with_options($axis, $ndim, $allow_duplicate) }};
}

#[macro_export]
macro_rules! unzip2 {
    ($pairs:expr $(,)?) => {{ $crate::_src::util::unzip2($pairs) }};
}

#[macro_export]
macro_rules! unzip3 {
    ($triples:expr $(,)?) => {{ $crate::_src::util::unzip3($triples) }};
}

#[macro_export]
macro_rules! stable_unique {
    ($items:expr $(,)?) => {{ $crate::_src::util::stable_unique($items) }};
}

#[macro_export]
macro_rules! stable_unique_fallible {
    ($items:expr $(,)?) => {{ $crate::_src::util::stable_unique_fallible($items) }};
}

#[macro_export]
macro_rules! stable_unique_protocol {
    ($items:expr $(,)?) => {{ $crate::_src::util::stable_unique_protocol($items) }};
}

#[macro_export]
macro_rules! ordered_set {
    () => {{ $crate::_src::util::OrderedSet::new() }};
}

#[macro_export]
macro_rules! ordered_set_protocol {
    () => {{ $crate::_src::util::OrderedSetProtocol::new() }};
}

#[macro_export]
macro_rules! fallible_ordered_set {
    () => {{ $crate::_src::util::FallibleOrderedSet::new() }};
}

#[macro_export]
macro_rules! subvals {
    ($list:expr, $replacements:expr $(,)?) => {{ $crate::_src::util::subvals($list, $replacements) }};
}

#[macro_export]
macro_rules! split_list {
    ($args:expr, $sizes:expr $(,)?) => {{ $crate::_src::util::split_list($args, $sizes) }};
}

#[macro_export]
macro_rules! split_list_checked {
    ($args:expr, $sizes:expr $(,)?) => {{ $crate::_src::util::split_list_checked($args, $sizes) }};
}

#[macro_export]
macro_rules! partition_list {
    ($mask:expr, $list:expr $(,)?) => {{ $crate::_src::util::partition_list($mask, $list) }};
}

#[macro_export]
macro_rules! merge_lists {
    ($mask:expr, $false_values:expr, $true_values:expr $(,)?) => {{ $crate::_src::util::merge_lists($mask, $false_values, $true_values) }};
}

#[macro_export]
macro_rules! subs_list {
    ($substitutions:expr, $source:expr, $base:expr $(,)?) => {{ $crate::_src::util::subs_list($substitutions, $source, $base) }};
}

#[macro_export]
macro_rules! subs_list2 {
    ($substitutions1:expr, $substitutions2:expr, $source1:expr, $source2:expr, $base:expr $(,)?) => {{ $crate::_src::util::subs_list2($substitutions1, $substitutions2, $source1, $source2, $base) }};
}

#[macro_export]
macro_rules! concatenate {
    ($sequences:expr $(,)?) => {{ $crate::_src::util::concatenate($sequences) }};
}

#[macro_export]
macro_rules! flatten {
    ($sequences:expr $(,)?) => {{ $crate::_src::util::flatten($sequences) }};
}

#[macro_export]
macro_rules! unflatten {
    ($values:expr, $lengths:expr $(,)?) => {{ $crate::_src::util::unflatten($values, $lengths) }};
}

#[macro_export]
macro_rules! tuple_insert {
    ($tuple:expr, $index:expr, $value:expr $(,)?) => {{ $crate::_src::util::tuple_insert($tuple, $index, $value) }};
}

#[macro_export]
macro_rules! tuple_delete {
    ($tuple:expr, $index:expr $(,)?) => {{ $crate::_src::util::tuple_delete($tuple, $index) }};
}

#[macro_export]
macro_rules! tuple_update {
    ($tuple:expr, $index:expr, $value:expr $(,)?) => {{ $crate::_src::util::tuple_update($tuple, $index, $value) }};
}

#[macro_export]
macro_rules! ceil_of_ratio {
    ($x:expr, $y:expr $(,)?) => {{ $crate::_src::util::ceil_of_ratio($x, $y) }};
}

#[macro_export]
macro_rules! py_args_map {
    ($args:expr, $callback:expr $(,)?) => {{ $crate::_src::util::py_args_map($args, $callback) }};
}

#[macro_export]
macro_rules! py_args_map2 {
    ($args:expr, $ys:expr, $callback:expr $(,)?) => {{ $crate::_src::util::py_args_map2($args, $ys, $callback) }};
}

#[macro_export]
macro_rules! py_args_filter_with_mask {
    ($args:expr, $mask:expr $(,)?) => {{ $crate::_src::util::py_args_filter_with_mask($args, $mask) }};
}

#[macro_export]
macro_rules! toposort {
    ($end_nodes:expr $(,)?) => {{ $crate::_src::util::toposort($end_nodes) }};
}

pub use crate::{
    _original_func, canonicalize_axis, canonicalize_axis_tuple, ceil_of_ratio, concatenate,
    distributed_debug_log, either_left, either_right, fallible_ordered_set, flatten, fun_name,
    fun_qual_name, hashable, hashable_function, hashable_partial, hashable_wrapper, immutable,
    maybe_named_axis, merge_lists, moveaxis, ordered_set, ordered_set_protocol, partition_list,
    pprint_bytes, py_args_filter_with_mask, py_args_map, py_args_map2, set_module,
    set_test_event_listener, split_list, split_list_checked, stable_unique, stable_unique_fallible,
    stable_unique_protocol, subs_list, subs_list2, subvals, test_event, toposort, tuple_delete,
    tuple_insert, tuple_update, unflatten, unhashable, unzip2, unzip3, wrap_name, wraps,
};
