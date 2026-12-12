# PJRT error transport review

Review status: bounded acceptance; no actionable P1/P2 implementation defect
found in the requested PJRT error-transport slice for the configured 64-bit
MinGW Windows target. This review does not claim compatibility with a real
PJRT plugin, backend, client, device, executable, or Unix runtime.

## Contract and source checks

- Compared `jaxlib/pjrt_error.rs` with the unchanged pinned header
  `jaxlib/native/xla/pjrt/c/pjrt_c_api.h` from XLA revision
  `97b8433b3ed82b78b742f751d2c7f510e5d78d25`. The three callback typedefs,
  argument layouts, pointer slot order, and C calling convention match.
- The adapter reads only the three error slots. It checks each slot's end
  against the copied reported extent before reading it, rejects null covered
  slots, and does not model or retain a full foreign API-table reference.
  `PJRT_ERROR_DESTROY_ARGS_SIZE`, `PJRT_ERROR_MESSAGE_ARGS_SIZE`, and
  `PJRT_ERROR_GET_CODE_ARGS_SIZE` are derived from the last field, yielding
  the required 24, 40, and 28-byte prefixes (the Rust GetCode record is 32
  bytes only because of tail padding).
- `PJRT_Error` and the extension pointer are distinct opaque Rust handles.
  `PjrtErrorApi` and `PjrtOwnedError` carry the loader/API borrow marker and a
  non-Send/non-Sync marker; the owned guard retains the exact callbacks and
  drops each adopted error once through that API's destroy callback. The
  loader borrow prevents closing/unloading while a view or owned error lives.
- Null operation results become `Ok(None)`. Message bytes are copied by their
  explicit size, preserving NULs and invalid UTF-8. Null-positive lengths,
  over-`isize::MAX` lengths, pointer-range overflow, and allocation failure
  are handled without constructing an invalid slice. A secondary GetCode
  error is copied only for its message/diagnostic, destroyed directly without
  recursive conversion, and leaves the primary message/details intact even
  when the secondary copy cannot allocate.
- Known PJRT codes map to the pinned set and unknown producer values remain
  raw `i32`; no closed enum is used for FFI storage.

## Native evidence and checks

The real C DSO fixture is compiled from the pinned header and has its own
allocator, primary/secondary destruction counters, and no backend objects or
operations. With:

```text
CC=C:\\tools\\msys64\\mingw64\\bin\\x86_64-w64-mingw32-gcc.exe
PATH=C:\\tools\\msys64\\mingw64\\bin;C:\\tools\\msys64;...
```

the following checks passed with no skipped tests:

- `cargo test -p jaxlib`: 1 loader unit test, 10 ABI-prefix tests, 9 PJRT
  error-transport tests, 4 loader integration tests, and 1 loader
  compile-fail doc test passed.
- `cargo clippy -p jaxlib --lib --tests -- -D warnings` passed.
- `cargo clippy -p jaxlib --test pjrt_error_test -- -D warnings` passed.
- `cargo test -p jaxlib --doc` passed, including the loader-borrow check.
- `rustfmt --edition 2024 --check jaxlib/pjrt_error.rs
  jaxlib/tests/pjrt_error_test.rs` passed.
- The fixture independently compiled with `-std=c11 -Wall -Wextra -Werror`.

The tests exercised arbitrary message bytes, empty/null and non-null/zero
messages, null-positive, oversized, pointer-overflow, and allocation-failure
paths; all known codes plus an unknown code; null-success; short/null table
guards; secondary-error ownership; and exact primary/secondary destruction
counts. Loader fixture cleanup removes the unloaded DLL and its exact output
directory, and the loader doc check verifies mutable close is rejected while a
borrowed API view exists.

## Evidence limits

The negative slot tests assert that `error_api` returns before any operation
callback can be used, while the source ordering establishes the pre-read
guards. The fixture does not expose per-callback invocation counters for that
constructor-only path, and the unknown-code runtime case is positive
`1234` rather than a negative or boundary `i32`; these are test-strengthening
opportunities, not observed production defects. The fixture is not a real
PJRT backend and does not establish arbitrary untrusted-DLL safety beyond the
documented unsafe preconditions.

The fresh project-local Rust GitNexus receipt is
`.gitnexus/rust-jax/analyze-rust-guard.last.json` (243 files, 5,396 nodes,
8,991 edges). Local helper queries found `error_api`'s eight focused test
callers and `convert_raw`'s `convert_result` caller plus message/code/RAII
edges, with `epistemic: exact`; the connected MCP registry did not expose
`rust-jax`, so no claim is based on that disconnected service. No production,
Cargo, native fixture, graph, or index file was changed by this review.
