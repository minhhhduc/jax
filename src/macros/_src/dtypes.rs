//! Function-like macro forms for the translated dtype helpers.
//!
//! Every macro forwards to the canonical function path. Macro arguments are
//! ordinary Rust expressions and are evaluated once by the forwarded call.

#[macro_export]
macro_rules! jax_dtype {
    ($config:expr, $dtype:expr $(,)?) => {{ $crate::_src::dtypes::jax_dtype($config, $dtype) }};
}
#[macro_export]
macro_rules! default_int_dtype {
    ($config:expr $(,)?) => {{ $crate::_src::dtypes::default_int_dtype($config) }};
}
#[macro_export]
macro_rules! default_uint_dtype {
    ($config:expr $(,)?) => {{ $crate::_src::dtypes::default_uint_dtype($config) }};
}
#[macro_export]
macro_rules! default_float_dtype {
    ($config:expr $(,)?) => {{ $crate::_src::dtypes::default_float_dtype($config) }};
}
#[macro_export]
macro_rules! default_complex_dtype {
    ($config:expr $(,)?) => {{ $crate::_src::dtypes::default_complex_dtype($config) }};
}
#[macro_export]
macro_rules! canonicalize_dtype {
    ($config:expr, $dtype:expr $(,)?) => {{ $crate::_src::dtypes::canonicalize_dtype($config, $dtype) }};
}
#[macro_export]
macro_rules! canonicalize_explicit_dtype {
    ($config:expr, $dtype:expr $(,)?) => {{ $crate::_src::dtypes::canonicalize_explicit_dtype($config, $dtype) }};
}
#[macro_export]
macro_rules! canonicalize_explicit_dtype_with_name {
    ($config:expr, $dtype:expr, $name:expr $(,)?) => {{ $crate::_src::dtypes::canonicalize_explicit_dtype_with_name($config, $dtype, $name) }};
}
#[macro_export]
macro_rules! itemsize_bits {
    ($dtype:expr $(,)?) => {{ $crate::_src::dtypes::itemsize_bits($dtype) }};
}
#[macro_export]
macro_rules! to_numeric_dtype {
    ($dtype:expr $(,)?) => {{ $crate::_src::dtypes::to_numeric_dtype($dtype) }};
}
#[macro_export]
macro_rules! to_inexact_dtype {
    ($dtype:expr $(,)?) => {{ $crate::_src::dtypes::to_inexact_dtype($dtype) }};
}
#[macro_export]
macro_rules! to_floating_dtype {
    ($dtype:expr $(,)?) => {{ $crate::_src::dtypes::to_floating_dtype($dtype) }};
}
#[macro_export]
macro_rules! to_complex_dtype {
    ($dtype:expr $(,)?) => {{ $crate::_src::dtypes::to_complex_dtype($dtype) }};
}
#[macro_export]
macro_rules! scalar_type_to_dtype {
    ($config:expr, $scalar:expr, $value:expr $(,)?) => {{ $crate::_src::dtypes::scalar_type_to_dtype($config, $scalar, $value) }};
}
#[macro_export]
macro_rules! scalar_type_of {
    ($dtype:expr $(,)?) => {{ $crate::_src::dtypes::scalar_type_of($dtype) }};
}
#[macro_export]
macro_rules! check_valid_dtype {
    ($dtype:expr $(,)?) => {{ $crate::_src::dtypes::check_valid_dtype($dtype) }};
}
#[macro_export]
macro_rules! issubdtype {
    ($dtype:expr, $parent:expr $(,)?) => {{ $crate::_src::dtypes::issubdtype($dtype, $parent) }};
}
#[macro_export]
macro_rules! isdtype {
    ($dtype:expr, $kind:expr $(,)?) => {{ $crate::_src::dtypes::isdtype($dtype, $kind) }};
}
#[macro_export]
macro_rules! lattice_result_type {
    ($config:expr, $inputs:expr $(,)?) => {{ $crate::_src::dtypes::lattice_result_type($config, $inputs) }};
}
#[macro_export]
macro_rules! lattice_builtin_result_type {
    ($config:expr, $inputs:expr $(,)?) => {{ $crate::_src::dtypes::lattice_builtin_result_type($config, $inputs) }};
}
#[macro_export]
macro_rules! result_type_with_weak_flag {
    ($config:expr, $inputs:expr $(,)?) => {{ $crate::_src::dtypes::result_type_with_weak_flag($config, $inputs) }};
}
#[macro_export]
macro_rules! result_type {
    ($config:expr, $inputs:expr $(,)?) => {{ $crate::_src::dtypes::result_type($config, $inputs) }};
}
#[macro_export]
macro_rules! promote_types {
    ($config:expr, $left:expr, $right:expr $(,)?) => {{ $crate::_src::dtypes::promote_types($config, $left, $right) }};
}
#[macro_export]
macro_rules! safe_to_cast {
    ($config:expr, $input:expr, $output:expr $(,)?) => {{ $crate::_src::dtypes::safe_to_cast($config, $input, $output) }};
}
#[macro_export]
macro_rules! short_dtype_name {
    ($dtype:expr $(,)?) => {{ $crate::_src::dtypes::short_dtype_name($dtype) }};
}

pub use crate::{
    canonicalize_dtype, canonicalize_explicit_dtype, canonicalize_explicit_dtype_with_name,
    check_valid_dtype, default_complex_dtype, default_float_dtype, default_int_dtype,
    default_uint_dtype, isdtype, issubdtype, itemsize_bits, jax_dtype, lattice_builtin_result_type,
    lattice_result_type, promote_types, result_type, result_type_with_weak_flag, safe_to_cast,
    scalar_type_of, scalar_type_to_dtype, short_dtype_name, to_complex_dtype, to_floating_dtype,
    to_inexact_dtype, to_numeric_dtype,
};
