# PJRT plugin initialization review

Status: bounded acceptance; no actionable P1/P2 defect found in the requested
low-level `PJRT_Plugin_Initialize` slice for the configured 64-bit MinGW
Windows target.

## Scope and source authority

The review covered `jaxlib/pjrt_plugin.rs`, its C fixture
`jaxlib/native/tests/pjrt_plugin_initialize.c`, and
`jaxlib/tests/pjrt_plugin_test.rs`, together with the existing loader and
accepted PJRT error transport. Layout and callback signatures were compared
with the unchanged pinned header
`jaxlib/native/xla/pjrt/c/pjrt_c_api.h` from XLA revision
`97b8433b3ed82b78b742f751d2c7f510e5d78d25`.

The adapter is correctly limited to the four required table slots. It checks
pointer nullness/alignment, the outer and nested version prefixes, major and
nonnegative version values, and each required slot extent before reading a
callback. The initialization argument record uses the C-derived 16-byte
prefix, a null extension pointer, and performs one explicit foreign call per
`initialize` invocation. The implementation does not add a Rust singleton or
automatic retry; callers can explicitly invoke it again after a native
failure, leaving registry/device-type state to native PJRT.

`PjrtPluginApi` captures the initialization callback and same-API
`PjrtErrorApi` in a lifetime-bound, non-`Send`/non-`Sync` view. A returned
error is copied through that exact callback set and destroyed once by the
existing RAII transport. The loader borrow makes closing/unloading
incompatible with a live API view; the module's compile-fail example emitted
the expected `E0502` mutable-close/borrow conflict.

## Native verification

The real C DSO fixture is compiled with the configured
`x86_64-w64-mingw32-gcc` compiler against the pinned header and loaded through
the Windows OS loader. It records initialization calls, exact argument size
and extension nullability, native error destruction, and exports C-derived
offset/size probes. Tests cover:

- successful initialization and owner close/unload cleanup;
- an owned native failure with exact message and
  `FAILED_PRECONDITION` code, one destructor call, no implicit retry, and a
  successful explicit retry;
- a short table prefix and null error/initialization slots, with no
  initialization callback call; and
- C/Rust agreement for the initialization slot offset, table end, and
  argument prefix size.

Focused checks passed:

- `CC=C:\\tools\\msys64\\mingw64\\bin\\x86_64-w64-mingw32-gcc.exe cargo test -p jaxlib --test pjrt_plugin_test -- --nocapture` — 5 passed.
- `cargo clippy -p jaxlib --test pjrt_plugin_test -- -D warnings` — passed.
- `cargo test -p jaxlib --doc pjrt_plugin -- --nocapture` — compile-fail
  lifetime test passed and reported `E0502`.

## Residual boundaries

This is ABI/ownership evidence only. The fixture is not a real PJRT backend
and does not establish plugin registry compatibility, attributes, clients,
devices, buffers, compilation, execution, or a complete native
`initialize_pjrt_plugin` wrapper. Unix runtime and non-64-bit layouts were not
exercised. The current Rust GitNexus receipt is the separate project index
(243 files, 5,396 nodes, 8,991 edges) and is stale relative to this plugin
slice; no graph/index or global metadata was refreshed or changed for this
review.
