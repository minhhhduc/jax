# Logging configuration contract

Source: `jax/jax/_src/logging_config.py` (JAX 0.12.1). Rust mapping:
`src/_src/logging_config.rs`, tests in `tests/logging_config_test.rs`.

The Rust module preserves the source level names and values (`CRITICAL`/
`FATAL` 50, `ERROR` 40, `WARNING` 30, `INFO` 20, `DEBUG` 10, and `NOTSET`
0), the TensorFlow/Abseil mapping, the `jax`/`jaxlib` root logger registry,
handler replacement, and the source `_logging_level_set` restoration quirk.
The built-in stream handler uses the source field order
`{levelname}:{asctime}:{name}:{lineno}: {message}` and defaults to stderr.
Its handler threshold remains `NOTSET`, matching Python propagation; logger
levels perform normal filtering before child handlers propagate to roots.

Debug-module configuration disables the previous entries, attaches one shared
debug handler per logger identity, records every requested `(logger, previous
level)` tuple, and restores those tuples in order. The source's debug filter is
retained: it accepts records only when the `jax` logger level is greater than
`DEBUG`, preventing duplicate output when global logging is already `DEBUG`.

`jaxlib.utils.absl_set_min_log_level` is exposed upstream only through the
nanobind `jaxlib/utils.cc` module. No direct C/C++ ABI or headers are present
in this Rust checkout. `_set_cpp_min_log_level` therefore calls an explicit
`CppMinLogLevelProvider` installed by the eventual native integration; absent
that provider, valid non-`NOTSET` updates return
`NativeProviderUnavailable` rather than using Python, a fake success, or a
silent fallback. `None` and `NOTSET` preserve the source no-op branch.

The Rust formatter renders the source timestamp shape in UTC because the
standard library does not provide a portable local-time formatter; the host
handler/provider boundary remains available for platform-local formatting.
Native C++ logging, platform-local timezone selection, and other host logging
integration remain active obligations until a verified native/provider
contract is connected.

The module provides function and function-like macro forms for the translated
configuration/update and emission entry points; macros forward to the same
core and evaluate each expression once.
