# Abseil logging-level native boundary

Status: source-verified adapter finding; no implementation added.

Baseline: JAX 0.12.1 (`jax-v0.12.1`), analyzed commit
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`.

## Source path and exact operation

- `jax/jax/_src/logging_config.py:50-60` validates the string level, maps it
  through `_tf_cpp_map`, and calls `utils.absl_set_min_log_level(log_level)`.
- `jax/jax/_src/lib/__init__.py:104` imports `jaxlib.utils`.
- `jax/jaxlib/utils.pyi:36` declares
  `absl_set_min_log_level(arg: int, /) -> None`.
- `jax/jaxlib/utils.cc:439-441` defines the native scalar function:

  `void SetMinLogLevel(int severity) {`
  `  absl::SetMinLogLevel(static_cast<absl::LogSeverityAtLeast>(severity));`
  `}`

- `jax/jaxlib/utils.cc:465-469` binds it as
  `m.def("absl_set_min_log_level", &SetMinLogLevel)`.

The function body is Python-independent: it performs one cast and one call to
Abseil. It has no buffer, callback, allocation, or returned ownership. The
input is an `int`; the return is `void`. Invalid integer discriminants are not
validated by this wrapper; the source's Python caller supplies values 0-3.

## Linkage and build facts

`SetMinLogLevel` is inside the anonymous namespace in `utils.cc:40-447`, so it
has internal linkage and no reusable external C++ symbol. There is no
`utils.h` declaration and no existing C ABI export. `utils.cc` itself includes
`Python.h` and nanobind (`:16,34`) because the same extension contains Python
helpers and bindings, even though this scalar helper does not use them.

`jax/jaxlib/BUILD:378-396` defines `nanobind_pywrap_extension(name =
"utils", srcs = ["utils.cc"])`. Its deps include Abseil
`absl/base:log_severity`, `absl/log:globals`, cleanup/containers/strings/
synchronization, `@nanobind`, TSL platform, and
`@xla//third_party/python_runtime:headers` (`:381-395`). The packaged `jaxlib`
and `jax` targets depend on `:utils` (`:56-71,155-175`).

## Adapter conclusion

Unlike PyTree, this is a genuine scalar native boundary: a thin C ABI shim can
expose the same one-call operation without changing an algorithm. However, a
separate translation unit cannot call the existing `SetMinLogLevel` symbol
because of anonymous-namespace linkage. Reusing the exact existing function
requires an additional exported wrapper in `utils.cc`; a separate adapter can
instead call `absl::SetMinLogLevel` directly, but that duplicates the one-line
forwarder rather than reusing the unaltered internal symbol.

The adapter must link against the same Abseil logging implementation/instance
used by the native JAX/XLA process. A separately linked copy could change a
different global logging state. The source does not provide a prebuilt
Python-free API or prove a stable C ABI, so symbol/export and shared-Abseil
linkage remain integration checks, not assumptions. No adapter, global setting,
or native source was changed here.
