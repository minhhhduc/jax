# Logging configuration independent review

Review date: 2026-12-10

Scope: `jax/jax/_src/logging_config.py`, `src/_src/logging_config.rs`,
`tests/logging_config_test.rs`, and the logging contract. This is a focused
review of the translated configuration/provider slice, not a whole-project
logging or JAX completion claim.

## Findings

### P1 — The logger registry is not connected to production Rust log producers

The only `emit_log`/`logging_config` callers in the Rust checkout are the
focused tests (`src/_src/logging_config.rs:365-400` and
`tests/logging_config_test.rs`); no translated runtime module routes its logs
through this registry. The source has required runtime paths in
`jax/tests/logging_test.py:137-259` (debug-module selection, global INFO/DEBUG
and no-log toggling, duplicate-output prevention), and source producers such
as `jax/jax/_src/hardware_utils.py:159-165,188-190` call the `jax` logger.

The translated hardware probes instead use a separate optional callback at
`src/_src/hardware_utils.rs:192-214`; with its default `None`, the source
warning/debug events are dropped, and changing the global `jax`/`jaxlib` level
cannot affect them. This makes the configuration API appear green in isolated
tests while real Rust execution emits neither the required JAX logs nor the
source severity filtering.

Fix by routing translated producers through the shared logging hierarchy (for
example, map hardware diagnostics to `jax._src.hardware_utils` with Debug and
Warning levels) and add Rust-only equivalents of the source logging tests:
global WARNING/INFO/DEBUG and `None` transitions, per-module debug selection,
one-output duplicate checks, and stderr/provider delivery. Keep the C++ setter
as the explicit native provider seam; this finding does not request a fake ABI
or a rewrite of native logging.

## Source-equivalent behavior verified

- Level names and values match the source: CRITICAL/FATAL 50, ERROR 40,
  WARNING/WARN 30, INFO 20, DEBUG 10, and NOTSET 0. Invalid C++ map names
  return a source-shaped supported-level message; `None` and `NOTSET` preserve
  the no-op native-provider branch (`src/_src/logging_config.rs:42-55,264-285`).
- The `jax` and `jaxlib` roots receive one shared default handler with its
  threshold at NOTSET (`:287-320`). The post-set level is stored and restored,
  including the source `_logging_level_set` quirk.
- Filtering is applied at the origin logger through `effective_level`; while
  propagating, ancestor logger levels are not rechecked, and each ancestor
  handler's own threshold is applied (`:230-243,365-400`). Thus global
  WARNING plus a child DEBUG module delivers to both the child debug handler
  and the `jax` NOTSET handler, while global DEBUG suppresses the debug handler
  through `_DebugHandlerFilter` and leaves one default delivery. This matches
  the source's `_DebugHandlerFilter` and Python handler propagation rather than
  incorrectly filtering again at ancestors.
- Debug-module duplicate requests retain one shared handler by identity but
  record every `(logger, previous level)` tuple; disabling restores tuples in
  insertion order, including the source repeated-entry restoration quirk
  (`:204-228,323-362`; focused test lines 80-100).
- Handler callbacks run after the registry lock is released (`:365-400`), and
  provider callbacks are cloned before invocation (`:279-285`), so reentrant
  callback/provider operations do not hold the corresponding mutex. Handler
  ordering follows child-to-parent traversal and insertion order.
- The formatter preserves source field order and millisecond shape. UTC output
  is the contract's explicit portable limitation in place of Python local time
  (`:403-428`; test lines 136-149).
- Function-like macros forward to the same functions and evaluate each supplied
  expression once (`src/_src/logging_config.rs:474-487`; test lines 151-172).

## Native/provider boundary

`_set_cpp_min_log_level` maps valid levels to the source TensorFlow/Abseil
values and returns `NativeProviderUnavailable` when no explicit
`CppMinLogLevelProvider` is installed (`src/_src/logging_config.rs:84-109,
264-285`). This is the correct active capability boundary: it does not claim
native success, use Python, or invent a C++ ABI. Provider failures are returned
as `NativeProvider`; `None` and `NOTSET` do not invoke it. Native C++ logging,
platform-local timezone formatting, and runtime caller wiring remain active
integration obligations.

## Verification

On Windows:

- `cargo test --test logging_config_test`: **7 passed**.
- `cargo clippy --test logging_config_test -- -D warnings`: **passed**.

The focused tests cover aliases/provider absence, root handler replacement,
duplicate debug identity/restoration, combined INFO/DEBUG duplicate filtering,
formatter shape, and macro evaluation. They do not exercise production
callers, source `logging_test.py` subprocess behavior, translated hardware
log routing, or the native provider ABI.

The pinned source checkout remains JAX 0.12.1 at commit
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`. The fresh partition manifest
contains `jax/_src/logging_config.py` in
`jax-v0-12-1-partition-src-root-20261210`; no graph/index state was modified.
The existing Rust GitNexus index predates the current logging file timestamps,
so caller absence here is established by direct `rg` source inspection, not by
stale graph evidence.

