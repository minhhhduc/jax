# PJRT client devices fix-round-1 review

Review date: 2026-12-12.

Scope: follow-up commit `771267c` against the original review of
`c4c768f8faee3569a88349f97b3b2e539d151610`. The pinned authorities remain JAX
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`, XLA PJRT header
`97b8433b3ed82b78b742f751d2c7f510e5d78d25`, and the device contract's audited
end offset 296.

## Original finding status

### P1 array alignment/range validation - fixed

`client_devices` now rejects nonzero-count null arrays, checked byte-count
overflow or values above `isize::MAX`, misaligned array pointers, and checked
end-address overflow before `from_raw_parts` (`jaxlib/pjrt_client.rs:1234-1266`).
The zero-count branch returns an empty vector before requiring an array pointer,
matching the contract's permitted zero-count/null combination. Every element
is still checked for null after the slice is formed.

The fresh fixture modes exercise null array, null element, misalignment, and
wrapping address cases (22, 23, 27, and 28), and the focused test expects an
owned `InvalidOutput` error for each.

### P2 ABI-probe assertions - substantially fixed

The test now calls and asserts every newly exported target-slot probe, all four
skipped-slot offsets, the API end, API alignment, every new record's
`PJRT_STRUCT_SIZE`, C `sizeof`, and C/Rust alignment. The process-index and
description scalar tails therefore verify the 28-byte `int` records, and the
addressability record verifies the 25-byte `bool` tail. The real fixture is
compiled against the pinned SDK header.

## Remaining findings

### P2 - Argument-field offset probes are still absent

- Locations: `jaxlib/native/tests/pjrt_client.c:552-586` and
  `jaxlib/tests/pjrt_client_test.rs:309-417`.
- The fixture exports record macro sizes, padded C sizes, and alignments, but
  does not export `offsetof` for each bound record's fields. The test therefore
  cannot detect a same-size field reorder or an incorrect field offset hidden
  by matching total size/alignment. The contract's ABI-probe plan calls for
  field offsets as well as record sizes.
- Add C `offsetof` probes for each bound record field (including the scalar
  tails), then compare each probe to Rust `offset_of!` constants in the same
  real-fixture test. This is evidence hardening, not a newly observed runtime
  failure.

### P2 - Zero-sized outputs and complete per-operation error-first paths remain untested

- Locations: fixture callbacks `jaxlib/native/tests/pjrt_client.c:279-388`
  and negative tests `jaxlib/tests/pjrt_client_test.rs:800-883`.
- The follow-up covers malformed platform output, null arrays/elements,
  misaligned/wrapping arrays, null lookup outputs, null descriptions, and a
  broad native-error mode. It does not provide a mode with a valid zero-sized
  string output (including a null pointer) or a zero-count device array, so the
  `copy_bytes(size == 0)` and zero-count/null semantics are not exercised.
- Mode 26 is asserted for client operations plus `Device::id` and
  `is_addressable`, but not for device process-index, kind, debug string, user
  string, or local-hardware-ID getters. In particular, the current description
  getter fails first in mode 26, so those individual string/scalar operations'
  output fields are not independently proven to be ignored after a native
  error.
- Add valid zero-sized output fixtures and operation-specific error modes that
  write an output and return a native error, then assert the native error and
  absence of output adoption for every bound operation.

## Verified regressions and source behavior

- The 13 existing client/callback/deleter/destroy/lease tests still pass.
- `Rc<PjrtClientInner>` still keeps callback state and the strong loader lease
  alive through device use and the one final native destroy. Same-client native
  device pointers still use the cache/identity path, and device metadata works
  after the outer client handle is dropped.
- Platform UTF-8 conversion/normalization, explicit byte-sized copies, signed
  `int` mappings, addressability-before-local-ID ordering, and borrowed native
  device/description ownership remain source-consistent with the pinned
  `py_client.h`/`py_device.cc` and PJRT header.
- No poisoned array pointer is read on an error path: `call` returns before
  output handling, and the newly added malformed-pointer checks precede slice
  construction.
- The callback-error-factory abort behavior is still the separate pending user
  policy gate. This review does not select it, claim source equivalence for it,
  or deactivate the whole client slice.

## Verification

- With `CC=C:\\tools\\msys64\\mingw64\\bin\\x86_64-w64-mingw32-gcc.exe`,
  `cargo test -p jaxlib --test pjrt_client_test -- --nocapture`: **13 passed**.
- `cargo test -p jaxlib --lib`: **1 passed**.
- `cargo clippy -p jaxlib --test pjrt_client_test -- -D warnings`: **passed**.
- `cargo clippy -p jaxlib --lib --tests -- -D warnings`: **passed**.
- `cargo fmt --all -- --check`: **passed**.
- GitNexus MCP still exposes no current `rust-jax` repository/index; the
  project Rust index remains known stale. Upstream depgraph data was only
  inspected/listed; no graph or index was refreshed or changed.

No production, Cargo, native artifact, Python, backend, graph, or index files
were changed by this review. The fixture is not a real CPU/GPU/TPU backend, so
backend execution remains unclaimed.
