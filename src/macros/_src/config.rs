//! Function-like macro forms for `jax::_src::config` helpers.
//!
//! These macros are intentionally thin forwards to the source-facing
//! functions.  Provider and enum types use a semicolon-separated type prefix
//! when Rust cannot infer them from an associated `Value` type.

#[macro_export]
macro_rules! parse_bool_value {
    ($value:expr $(,)?) => {{ $crate::_src::config::parse_bool_value($value) }};
}

#[macro_export]
macro_rules! bool_state_parser {
    ($provider:ty; $value:expr $(,)?) => {{ $crate::_src::config::bool_state_parser::<$provider>($value) }};
}

#[macro_export]
macro_rules! bool_state {
    ($config:expr, $name:expr, $default:expr, $help:expr, $lookup:expr, $options:expr $(,)?) => {{ $crate::_src::config::bool_state($config, $name, $default, $help, $lookup, $options) }};
}

#[macro_export]
macro_rules! optional_bool_state {
    ($config:expr, $name:expr, $default:expr, $help:expr, $lookup:expr, $options:expr $(,)?) => {{
        $crate::_src::config::optional_bool_state(
            $config, $name, $default, $help, $lookup, $options,
        )
    }};
}

#[macro_export]
macro_rules! string_state {
    ($config:expr, $name:expr, $default:expr, $help:expr, $lookup:expr, $options:expr $(,)?) => {{ $crate::_src::config::string_state($config, $name, $default, $help, $lookup, $options) }};
}

#[macro_export]
macro_rules! optional_string_state {
    ($config:expr, $name:expr, $default:expr, $help:expr, $lookup:expr, $options:expr $(,)?) => {{
        $crate::_src::config::optional_string_state(
            $config, $name, $default, $help, $lookup, $options,
        )
    }};
}

#[macro_export]
macro_rules! optional_string_state_value {
    ($config:expr, $name:expr, $default:expr, $help:expr, $lookup:expr, $options:expr $(,)?) => {{
        $crate::_src::config::optional_string_state_value(
            $config, $name, $default, $help, $lookup, $options,
        )
    }};
}

#[macro_export]
macro_rules! int_state {
    ($config:expr, $name:expr, $default:expr, $help:expr, $lookup:expr, $options:expr $(,)?) => {{ $crate::_src::config::int_state($config, $name, $default, $help, $lookup, $options) }};
}

#[macro_export]
macro_rules! float_state {
    ($config:expr, $name:expr, $default:expr, $help:expr, $lookup:expr, $options:expr $(,)?) => {{ $crate::_src::config::float_state($config, $name, $default, $help, $lookup, $options) }};
}

#[macro_export]
macro_rules! enum_state {
    ($config:expr, $name:expr, $values:expr, $default:expr, $help:expr, $lookup:expr, $options:expr $(,)?) => {{
        $crate::_src::config::enum_state(
            $config, $name, $values, $default, $help, $lookup, $options,
        )
    }};
}

#[macro_export]
macro_rules! enum_state_values {
    ($config:expr, $name:expr, $values:expr, $default:expr, $help:expr, $lookup:expr, $options:expr $(,)?) => {{
        $crate::_src::config::enum_state_values(
            $config, $name, $values, $default, $help, $lookup, $options,
        )
    }};
}

#[macro_export]
macro_rules! optional_enum_state {
    ($config:expr, $name:expr, $values:expr, $default:expr, $help:expr, $lookup:expr, $options:expr $(,)?) => {{
        $crate::_src::config::optional_enum_state(
            $config, $name, $values, $default, $help, $lookup, $options,
        )
    }};
}

#[macro_export]
macro_rules! optional_enum_state_value {
    ($config:expr, $name:expr, $values:expr, $default:expr, $help:expr, $lookup:expr, $options:expr $(,)?) => {{
        $crate::_src::config::optional_enum_state_value(
            $config, $name, $values, $default, $help, $lookup, $options,
        )
    }};
}

#[macro_export]
macro_rules! optional_enum_state_values {
    ($config:expr, $name:expr, $values:expr, $default:expr, $help:expr, $lookup:expr, $options:expr $(,)?) => {{
        $crate::_src::config::optional_enum_state_values(
            $config, $name, $values, $default, $help, $lookup, $options,
        )
    }};
}

#[macro_export]
macro_rules! enum_class_state {
    ($config:expr, $name:expr, $default:expr, $help:expr, $lookup:expr, $options:expr $(,)?) => {{ $crate::_src::config::enum_class_state($config, $name, $default, $help, $lookup, $options) }};
}

#[macro_export]
macro_rules! int_state_parser {
    ($provider:ty; $value:expr $(,)?) => {{ $crate::_src::config::int_state_parser::<$provider>($value) }};
}

#[macro_export]
macro_rules! int_state_parser_with_validator {
    ($provider:ty; $value:expr, $validator:expr $(,)?) => {{ $crate::_src::config::int_state_parser_with_validator::<$provider, _>($value, $validator) }};
}

#[macro_export]
macro_rules! float_state_parser {
    ($provider:ty; $value:expr $(,)?) => {{ $crate::_src::config::float_state_parser::<$provider>($value) }};
}

#[macro_export]
macro_rules! string_state_parser {
    ($provider:ty; $value:expr $(,)?) => {{ $crate::_src::config::string_state_parser::<$provider>($value) }};
}

#[macro_export]
macro_rules! optional_string_state_parser {
    ($provider:ty; $value:expr $(,)?) => {{ $crate::_src::config::optional_string_state_parser::<$provider>($value) }};
}

#[macro_export]
macro_rules! enum_string_state_parser {
    ($provider:ty; $value:expr, $options:expr $(,)?) => {{ $crate::_src::config::enum_string_state_parser::<$provider, _>($value, $options) }};
}

#[macro_export]
macro_rules! enum_string_state_parser_with_validator {
    ($provider:ty; $value:expr, $options:expr, $validator:expr $(,)?) => {{
        $crate::_src::config::enum_string_state_parser_with_validator::<$provider, _, _>(
            $value, $options, $validator,
        )
    }};
}

#[macro_export]
macro_rules! optional_enum_string_state_parser {
    ($provider:ty; $value:expr, $options:expr $(,)?) => {{ $crate::_src::config::optional_enum_string_state_parser::<$provider, _>($value, $options) }};
}

#[macro_export]
macro_rules! make_user_context {
    ($provider:expr, $default:expr $(,)?) => {{ $crate::_src::config::make_user_context($provider, $default) }};
}

#[macro_export]
macro_rules! flag {
    ($name:expr, $default:expr $(,)?) => {{ $crate::_src::config::flag($name, $default) }};
}

#[macro_export]
macro_rules! flag_with_hook {
    ($name:expr, $default:expr, $hook:expr $(,)?) => {{ $crate::_src::config::flag_with_hook($name, $default, $hook) }};
}

#[macro_export]
macro_rules! bool_flag {
    ($config:expr, $name:expr, $default:expr, $args:expr, $kwargs:expr $(,)?) => {{ $crate::_src::config::bool_flag($config, $name, $default, $args, $kwargs) }};
}

#[macro_export]
macro_rules! int_flag {
    ($config:expr, $name:expr, $default:expr, $args:expr, $kwargs:expr $(,)?) => {{ $crate::_src::config::int_flag($config, $name, $default, $args, $kwargs) }};
}

#[macro_export]
macro_rules! float_flag {
    ($config:expr, $name:expr, $default:expr, $args:expr, $kwargs:expr $(,)?) => {{ $crate::_src::config::float_flag($config, $name, $default, $args, $kwargs) }};
}

#[macro_export]
macro_rules! string_flag {
    ($config:expr, $name:expr, $default:expr, $args:expr, $kwargs:expr $(,)?) => {{ $crate::_src::config::string_flag($config, $name, $default, $args, $kwargs) }};
}

#[macro_export]
macro_rules! enum_flag {
    ($config:expr, $name:expr, $default:expr, $args:expr, $kwargs:expr $(,)?) => {{ $crate::_src::config::enum_flag($config, $name, $default, $args, $kwargs) }};
}

#[macro_export]
macro_rules! bool_flag_with_hook {
    ($config:expr, $name:expr, $default:expr, $hook:expr, $args:expr, $kwargs:expr $(,)?) => {{ $crate::_src::config::bool_flag_with_hook($config, $name, $default, $hook, $args, $kwargs) }};
}

#[macro_export]
macro_rules! int_flag_with_hook {
    ($config:expr, $name:expr, $default:expr, $hook:expr, $args:expr, $kwargs:expr $(,)?) => {{ $crate::_src::config::int_flag_with_hook($config, $name, $default, $hook, $args, $kwargs) }};
}

#[macro_export]
macro_rules! float_flag_with_hook {
    ($config:expr, $name:expr, $default:expr, $hook:expr, $args:expr, $kwargs:expr $(,)?) => {{ $crate::_src::config::float_flag_with_hook($config, $name, $default, $hook, $args, $kwargs) }};
}

#[macro_export]
macro_rules! string_flag_with_hook {
    ($config:expr, $name:expr, $default:expr, $hook:expr, $args:expr, $kwargs:expr $(,)?) => {{ $crate::_src::config::string_flag_with_hook($config, $name, $default, $hook, $args, $kwargs) }};
}

#[macro_export]
macro_rules! enum_flag_with_hook {
    ($config:expr, $name:expr, $default:expr, $hook:expr, $args:expr, $kwargs:expr $(,)?) => {{ $crate::_src::config::enum_flag_with_hook($config, $name, $default, $hook, $args, $kwargs) }};
}

#[macro_export]
macro_rules! enum_state_parser {
    ($provider:ty, $enum:ty; $value:expr $(,)?) => {{ $crate::_src::config::enum_state_parser::<$provider, $enum>($value) }};
}

#[macro_export]
macro_rules! enum_state_parser_with_validator {
    ($provider:ty, $enum:ty; $value:expr, $validator:expr $(,)?) => {{
        $crate::_src::config::enum_state_parser_with_validator::<$provider, $enum, _>(
            $value, $validator,
        )
    }};
}

#[macro_export]
macro_rules! bool_env {
    ($varname:expr, $default:expr $(,)?) => {{ $crate::_src::config::bool_env($varname, $default) }};
}

#[macro_export]
macro_rules! bool_env_from {
    ($varname:expr, $default:expr, $lookup:expr $(,)?) => {{ $crate::_src::config::bool_env_from($varname, $default, $lookup) }};
}

#[macro_export]
macro_rules! int_env {
    ($varname:expr, $default:expr $(,)?) => {{ $crate::_src::config::int_env($varname, $default) }};
}

#[macro_export]
macro_rules! int_env_from {
    ($varname:expr, $default:expr, $lookup:expr $(,)?) => {{ $crate::_src::config::int_env_from($varname, $default, $lookup) }};
}
#[macro_export]
macro_rules! parse_enum_class {
    ($value:expr $(,)?) => {{ $crate::_src::config::parse_enum_class($value) }};
}

#[macro_export]
macro_rules! register_initial_states {
    ($config:expr $(,)?) => {{ $crate::_src::config::register_initial_states($config) }};
}

#[macro_export]
macro_rules! register_initial_states_from {
    ($config:expr, $lookup:expr $(,)?) => {{ $crate::_src::config::register_initial_states_from($config, $lookup) }};
}

#[macro_export]
macro_rules! register_export_states {
    ($config:expr $(,)?) => {{ $crate::_src::config::register_export_states($config) }};
}

#[macro_export]
macro_rules! register_export_states_from {
    ($config:expr, $lookup:expr $(,)?) => {{ $crate::_src::config::register_export_states_from($config, $lookup) }};
}
#[macro_export]
macro_rules! register_debug_states {
    ($config:expr $(,)?) => {{ $crate::_src::config::register_debug_states($config) }};
}

#[macro_export]
macro_rules! register_debug_states_from {
    ($config:expr, $lookup:expr $(,)?) => {{ $crate::_src::config::register_debug_states_from($config, $lookup) }};
}
#[macro_export]
macro_rules! register_prng_states {
    ($config:expr $(,)?) => {{ $crate::_src::config::register_prng_states($config) }};
}

#[macro_export]
macro_rules! register_prng_states_from {
    ($config:expr, $lookup:expr $(,)?) => {{ $crate::_src::config::register_prng_states_from($config, $lookup) }};
}
#[macro_export]
macro_rules! register_check_states {
    ($config:expr $(,)?) => {{ $crate::_src::config::register_check_states($config) }};
}

#[macro_export]
macro_rules! register_check_states_from {
    ($config:expr, $lookup:expr $(,)?) => {{ $crate::_src::config::register_check_states_from($config, $lookup) }};
}

#[macro_export]
macro_rules! register_additional_states {
    ($config:expr $(,)?) => {{ $crate::_src::config::register_additional_states($config) }};
}

#[macro_export]
macro_rules! register_additional_states_from {
    ($config:expr, $lookup:expr $(,)?) => {{ $crate::_src::config::register_additional_states_from($config, $lookup) }};
}
#[macro_export]
macro_rules! register_compilation_cache_states {
    ($config:expr $(,)?) => {{ $crate::_src::config::register_compilation_cache_states($config) }};
}

#[macro_export]
macro_rules! register_compilation_cache_states_from {
    ($config:expr, $lookup:expr $(,)?) => {{ $crate::_src::config::register_compilation_cache_states_from($config, $lookup) }};
}
#[macro_export]
macro_rules! register_error_checking_states {
    ($config:expr $(,)?) => {{ $crate::_src::config::register_error_checking_states($config) }};
}

#[macro_export]
macro_rules! register_error_checking_states_from {
    ($config:expr, $lookup:expr $(,)?) => {{ $crate::_src::config::register_error_checking_states_from($config, $lookup) }};
}

#[macro_export]
macro_rules! register_numpy_states {
    ($config:expr $(,)? ) => {{ $crate::_src::config::register_numpy_states($config) }};
}

#[macro_export]
macro_rules! register_numpy_states_from {
    ($config:expr, $lookup:expr $(,)? ) => {{ $crate::_src::config::register_numpy_states_from($config, $lookup) }};
}

#[macro_export]
macro_rules! register_compiler_memory_runtime_states {
    ($config:expr $(,)?) => {{ $crate::_src::config::register_compiler_memory_runtime_states($config) }};
}

#[macro_export]
macro_rules! register_compiler_memory_runtime_states_from {
    ($config:expr, $lookup:expr $(,)?) => {{ $crate::_src::config::register_compiler_memory_runtime_states_from($config, $lookup) }};
}

#[macro_export]
macro_rules! register_runtime_states {
    ($config:expr $(,)?) => {{ $crate::_src::config::register_runtime_states($config) }};
}

#[macro_export]
macro_rules! register_runtime_states_from {
    ($config:expr, $lookup:expr $(,)?) => {{ $crate::_src::config::register_runtime_states_from($config, $lookup) }};
}
pub use crate::{
    bool_env, bool_env_from, bool_flag, bool_flag_with_hook, bool_state, bool_state_parser,
    enum_class_state, enum_flag, enum_flag_with_hook, enum_state, enum_state_parser,
    enum_state_parser_with_validator, enum_state_values, enum_string_state_parser,
    enum_string_state_parser_with_validator, flag, flag_with_hook, float_flag,
    float_flag_with_hook, float_state, float_state_parser, int_env, int_env_from, int_flag,
    int_flag_with_hook, int_state, int_state_parser, int_state_parser_with_validator,
    make_user_context, optional_bool_state, optional_enum_state, optional_enum_state_value,
    optional_enum_state_values, optional_enum_string_state_parser, optional_string_state,
    optional_string_state_parser, optional_string_state_value, parse_bool_value, parse_enum_class,
    register_additional_states, register_additional_states_from, register_check_states,
    register_check_states_from, register_compilation_cache_states,
    register_compilation_cache_states_from, register_compiler_memory_runtime_states,
    register_compiler_memory_runtime_states_from, register_debug_states,
    register_debug_states_from, register_error_checking_states,
    register_error_checking_states_from, register_export_states, register_export_states_from,
    register_initial_states, register_initial_states_from, register_numpy_states,
    register_numpy_states_from, register_prng_states, register_prng_states_from,
    register_runtime_states, register_runtime_states_from, string_flag, string_flag_with_hook,
    string_state, string_state_parser,
};
