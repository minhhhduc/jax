# Trace and PyArgs API-form review

## Result

Resolution recorded on 2026-12-13: test-only commit `6b11a5f` supplies the
missing executable macro coverage; independent acceptance is recorded in
`util-pyargs-macro-coverage.review.md`. Both are integrated through `3c899ce`.
The finding below records the original checkpoint and is resolved for the
bounded implemented surface; whole Trace/PyArgs and property frontiers remain
active.

No missing function or function-like macro form was found in the bounded
implemented Trace/PyArgs surface. One R11 verification gap remains: the
`PyArgs` `map2` and `filter_with_mask` bang forms are implemented as shared
forwards but are not invoked by an executable test. This is a P2 evidence gap,
not a production behavior finding.

The review target is the integrated primary worktree at `HEAD
78d0c0ddb4fe46d892edfe7ac5e9c613f2d7f35c`, including the accepted Trace state
and PyArgs slices. The pinned source is JAX 0.12.1 at
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`.

## Finding

### P2 — PyArgs `map2`/`filter_with_mask` bang forms lack invocation evidence

The implementations are present and correctly share the direct helpers:

- `src/_src/util.rs:1306-1338` provides `py_args_map`, `py_args_map2`, and
  `py_args_filter_with_mask`.
- `src/macros/_src/util.rs:149-163` defines one `$crate` forwarding macro for
  each helper, and `src/macros/_src/util.rs:166-169` re-exports the same forms
  through `jax::macros::_src::util`.
- `tests/util_pyargs_test.rs:68-73` invokes the direct `py_args_map` helper and
  `jax::py_args_map!`, proving one function/macro pair only.

There is no executable invocation of `jax::py_args_map2!`,
`jax::py_args_filter_with_mask!`, or their source-shaped facade aliases. The
thin expansions make an implementation defect unlikely, but R11 requires
equivalent forms to be compared, including argument evaluation and the
source-sensitive iterator/mask behavior already covered by direct method
tests. Add bounded macro invocations for both helpers (including at least one
source-shaped alias) and compare their results/errors with the direct helper;
do not duplicate the PyArgs algorithm in the macros.

No source or production change was made for this review.

## Verified Trace forms

The source `Trace` methods at `jax/jax/_src/core.py:796-844` are receiver
methods, not top-level function APIs:

| Source operation | Rust form | API-form conclusion |
| --- | --- | --- |
| `Trace.invalidate` (`815-816`) | `TraceRef::invalidate`, `TraceOwner::invalidate` at `src/_src/core.rs:996-998` | Ordinary receiver call; no bang form is required. The override seam is intentional. |
| `Trace.is_valid` (`818-819`) | `TraceRef::is_valid` at `src/_src/core.rs:1000-1002` | Ordinary receiver call; no free helper or macro is claimed. |
| `Trace.full_raise` (`837-838`) | `TraceRef::full_raise` at `src/_src/core.rs:1012-1015` | Inherent generic identity method; no macro is required or useful without a receiver. |
| `Trace.main` property (`841-843`) | `TraceRef::main` at `src/_src/core.rs:1017-1023` | Rust method-call adaptation; the generic property/attribute macro remains active. |
| `Trace.__repr__` (`821-822`) | `TraceRef` `Debug`/`Display` at `src/_src/core.rs:1063-1071` | Rust formatting traits are the operator/protocol adaptation, not function APIs. |
| `Trace.__init__` (`800-804`) and weak state | `trace_new`/`trace_weak` at `src/_src/core.rs:1095-1100` | Free source-shaped helpers have function and bang forms. |

`src/macros/_src/core.rs:77-85` contains the `trace_new!` and `trace_weak!`
forwards, and `src/macros/_src/core.rs:111` re-exports them through the
source-shaped facade. `tests/core_trace_test.rs:108-129` exercises the root
forms and lines `289-300` exercise source-shaped forms. Each macro input occurs
once and both forms call the same function core.

The typed default-error builders (`stage_value_error`,
`process_primitive_error`, and custom-call error builders) are explicitly
named error builders for source methods whose callback ABI is not implemented;
they are not presented as successful source APIs and do not need additional
function/bang/attribute forms. Tracer/Primitive dispatch, context/TLS, native
lowering, and derived interpreters remain outside this audit.

## Verified PyArgs forms and language adaptations

The pinned source class is `jax/jax/_src/util.py:697-726`:

- `__init__` (`698-702`) maps to the associated Rust constructor
  `PyArgs::new` at `src/_src/util.rs:875-899`; this is a constructor/method
  form, not a separately named free function. The validated provider
  constructor is a distinct Rust boundary and is not claimed as another source
  API.
- `args_kwargs` (`712-714`) maps to `PyArgs::args_kwargs` at
  `src/_src/util.rs:922-925` (and the protocol adapter at `778-780`). It is a
  source property/data accessor, so the Rust method call is intentional; no
  property attribute macro exists yet and none is falsely claimed.
- `map` (`715-718`), `map2` (`719-722`), and `filter_with_mask` (`705-710`)
  remain ordinary receiver methods at `src/_src/util.rs:958-1098`. Their
  source-shaped free helpers at `1306-1338` intentionally supply function
  forms, and all three have corresponding bang forwards at
  `src/macros/_src/util.rs:149-163`.
- `__len__` (`724-726`) maps to `PyArgs::len` at `src/_src/util.rs:938-943`.
  Rust has no Python `__len__` dispatch slot here; a method is the documented
  operator adaptation, not a missing `len!` macro.
- `args` and `kwargs` are source data fields (`701-702`), represented by the
  typed accessors `PyArgs::args`/`kwargs` at `928-935`. They are not source
  function APIs and do not require bang forms.

`map_protocol*`, provider-specific methods, `is_empty`, and the owned
`PyArgs::new` convenience path are Rust provider/representation boundaries,
not additional pinned source methods. Their absence from the macro facade is
therefore not an R10 gap.

## Why CacheInterface and Primitive do not change this conclusion

Two nearby examples deliberately add free helper plus bang forms around an
ordinary source method:

- `CacheInterface.get`/`put` are trait receiver methods in the Rust mapping at
  `src/_src/compilation_cache_interface.rs:30-45`; the generic free helpers
  `get`/`put` at `:59-65` and root/source-shaped bang forms at `:69-76` provide
  an explicit callable API without pretending a trait method is a macro.
- `Primitive.get_bind_params` is an ordinary Rust method at
  `src/_src/core.rs:1288-1290`; the source-shaped free helper
  `primitive_get_bind_params` at `:1572-1574` and its bang forward at
  `src/macros/_src/core.rs:67-70` preserve the same implementation. Its
  direct method and helper/macro forms are exercised in
  `tests/core_primitive_test.rs:169-196`.

These establish the project convention when a source method also needs a
receiver-independent helper. They do not require inventing free helpers for
every receiver method, field accessor, property, or operator trait. The PyArgs
map family already follows the convention; Trace's ordinary receiver methods
do not need it under the accepted Trace contract, which explicitly says no
function-like macro is required for those methods.

## Attribute and property boundary

No missing attribute macro is actionable in this bounded implementation:

- `Trace.main` is a source `@property` at `core.py:841`; the core Trace
  contract and accepted implementation explicitly leave generic property
  support active.
- `PyArgs.args_kwargs` is the owned `util.py#PyArgs.property` node; the PyArgs
  contract likewise leaves its property macro and dynamic descriptor behavior
  active.
- The existing `property-decorator.md` and newer property-descriptor research
  define the future read-only typed descriptor boundary. No class-level
  property object, implicit Rust field access, setter/deleter, cached-property
  runtime, or native C++ descriptor transport is claimed here.

This review therefore does not expand into unimplemented callbacks, whole-class
completion, property implementation, or native dispatch.

## Evidence and residuals

The primary Rust index is not refreshed for this docs-only audit; no graph or
index state was changed. Direct source inspection, the accepted contracts,
actual macro definitions, and existing invocation sites were used. No tests,
formatter, Cargo files, source files, graph/index data, Python runtime, commit,
or push were changed or run.

The only recommended follow-up is the bounded R11 test evidence for
`py_args_map2!` and `py_args_filter_with_mask!`; the API forms themselves are
present and share their direct function cores.
