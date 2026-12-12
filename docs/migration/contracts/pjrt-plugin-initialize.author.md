# PJRT plugin initialization implementation

This slice adds the low-level `PJRT_Plugin_Initialize` ABI adapter in
`jaxlib/pjrt_plugin.rs`. It binds only the three PJRT error callbacks and the
initialization callback. The adapter rechecks the aligned pointer, outer and
nested version sizes, nonnegative compatible major version, and exact covered
slot extents before reading any callback pointer. It retains no foreign table
reference and uses the existing `PjrtErrorApi`/`PjrtOwnedError` transport to
copy and destroy returned errors exactly once.

The argument record uses the pinned 16-byte end-of-last-field size and a null
extension pointer. `initialize_pjrt_plugin` and `PjrtPluginApi::initialize` are
explicitly unsafe: each invocation performs exactly one foreign call, does no
automatic retry, and leaves native registry/device-type state to the native
implementation. An explicit later invocation remains possible after a native
failure when the plugin permits it.

`jaxlib/native/tests/pjrt_plugin_initialize.c` is an ABI-only DSO fixture. It
records calls, argument size and extension nullability, returns an owned error
on demand, exposes null/undersized slot cases, and exports C-derived offset and
size probes. `jaxlib/tests/pjrt_plugin_test.rs` runs these cases through the
actual Windows loader and verifies successful and failed unload cleanup,
single-call/no-retry behavior, explicit retry, error copying/destruction, and
the target ABI constants.

Verification with the configured `x86_64-w64-mingw32` compiler:

- `cargo test -p jaxlib --test pjrt_plugin_test -- --nocapture` (5 passed)
- `cargo clippy -p jaxlib --test pjrt_plugin_test -- -D warnings` (passed)
- `rustfmt --edition 2024 --check jaxlib/pjrt_plugin.rs jaxlib/tests/pjrt_plugin_test.rs` (passed)

This remains a low-level table operation. Native registry initialization,
plugin attributes, clients, backend compatibility policy, and all later PJRT
operations remain active scope outside this slice.
