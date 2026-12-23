# PJRT client devices review

Review date: 2026-12-12.

Scope: commit `c4c768f8faee3569a88349f97b3b2e539d151610`, covering
`jaxlib/pjrt_client.rs`, `jaxlib/native/tests/pjrt_client.c`, and
`jaxlib/tests/pjrt_client_test.rs`. The review used the source contract
`docs/migration/contracts/pjrt-client-devices.md` (audited end offset 296),
its author note, the pinned JAX revision
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`, and the pinned XLA PJRT header
revision `97b8433b3ed82b78b742f751d2c7f510e5d78d25`.

## Findings

### P1 - Device-array output is converted to a Rust slice without alignment/range validation

- Location: `jaxlib/pjrt_client.rs:1235-1244`.
- Trigger: a native `PJRT_Client_Devices` or
  `PJRT_Client_AddressableDevices` callback returns a non-null pointer with a
  nonzero count, but the pointer is not aligned for `*mut PJRT_Device`, or the
  byte range `pointer .. pointer + count * size_of::<*mut PJRT_Device>()`
  wraps the address space.
- Consequence: `from_raw_parts` is reached after only checking the byte-count
  multiplication. A misaligned pointer or wrapping range violates its unsafe
  preconditions and can cause undefined behavior before the per-element null
  checks in `device_from_raw` run. The contract requires checked range and
  alignment before constructing the slice; a malformed native result must be
  returned as an owned adapter error.
- Suggested fix: after checked multiplication, reject a pointer whose address
  is not a multiple of `align_of::<*mut PJRT_Device>()`, and reject a failed
  `checked_add` for the end address before calling `from_raw_parts`. Keep the
  existing per-element null validation. Add fixture modes/tests for a null
  element, misaligned array pointer, and range overflow.

### P2 - New ABI probes are not compared by the Rust tests

- Locations: fixture exports `jaxlib/native/tests/pjrt_client.c:520-562` and
  test coverage `jaxlib/tests/pjrt_client_test.rs:181-219`.
- Trigger: the fixture exports offsets and `PJRT_STRUCT_SIZE` values for every
  newly bound client/device slot and argument record, but the test asserts only
  the existing create/destroy/KV sizes and the final end offset. It does not
  compare the new slot offsets, skipped-slot offsets, scalar-tail sizes
  (`int`/`bool`), or the new record sizes/alignment against Rust constants.
- Consequence: a future Rust layout or slot arithmetic drift can leave the
  focused suite green while passing a wrong record size or reading the wrong
  function pointer. This is especially relevant to the 28-byte `int` records
  and 25-byte `bool` record, whose `PJRT_STRUCT_SIZE` is smaller than padded C
  `sizeof`.
- Suggested fix: call every new C probe and compare it with the corresponding
  `offset_of!`/size constant, including the four skipped slots needed to prove
  append-only ordering and the C alignment/`sizeof` probes.

### P2 - Required malformed-output and error-before-output paths are not exercised

- Locations: fixture modes `21`, `23`, `24`, and `26` at
  `jaxlib/native/tests/pjrt_client.c:279-342`; tests at
  `jaxlib/tests/pjrt_client_test.rs:601-625`.
- Trigger: the added negative test covers only a null platform pointer with a
  nonzero size (mode 20) and a null device array with count 3 (mode 22).
  It does not exercise the fixture's null individual device, null lookup
  output, malformed sized string, description-output, or operation-error
  branches, nor assert that output fields are ignored on native-error paths.
- Consequence: regressions in per-element null rejection, lookup output
  adoption, explicit byte-range validation, or the required
  error-before-output-read ordering can pass while the device suite remains
  green.
- Suggested fix: add focused assertions for each fixture mode and verify the
  returned error class/details and native destroy count. Keep the fixture as
  the real header-compiled test double; no fake backend is needed.

## Verified behavior

- Header field order and target prefix end were checked directly: the bound
  slots end at `PJRT_Device_LocalHardwareId`, byte offset 288, with end offset
  296. The skipped slots are not read.
- Rust records use the header field names/order and the expected scalar types:
  `int` is `i32`, C `bool` is `bool`, and every operation initializes the
  extension pointer and output fields. Native errors are converted before the
  callers inspect output fields.
- Platform normalization (`cuda`, `rocm`, and `oneapi` to `gpu`) matches the
  pinned `py_client.h`/`py_device.cc` compatibility shim. Strings and device
  metadata are copied using explicit sizes; device handles retain the shared
  client owner and the identity cache preserves same-client native-pointer
  identity. Metadata remains callable after the outer client handle is dropped.
- `Rc<PjrtClientInner>` retains callback state and the strong loader lease, and
  the final owner performs one native destroy. The forgotten-client lease probe
  calls a symbol from the original module after loader drop; it does not open a
  second inspector DSO. Existing callback/deleter/destroy/lease regressions
  remain green.
- The callback-error-factory abort behavior remains the separate user policy
  gate from the client-create review. This review neither changes nor treats
  that pending policy as source equivalence.

## Verification

- `CC=C:\\tools\\msys64\\mingw64\\bin\\x86_64-w64-mingw32-gcc.exe cargo test -p jaxlib --test pjrt_client_test -- --nocapture`: **13 passed**.
- `cargo test -p jaxlib --lib`: **1 passed**.
- `cargo clippy -p jaxlib --test pjrt_client_test -- -D warnings`: **passed**.
- `cargo clippy -p jaxlib --lib --tests -- -D warnings`: **passed**.
- `cargo fmt --all -- --check`: **passed**.
- GitNexus MCP did not expose a current `rust-jax` repository/index; the
  available project index is known stale, so no current Rust graph impact or
  freshness claim is made. The upstream depgraph stores were listed/read-only;
  no graph or index was changed.

No production, Cargo, native artifact, Python, backend, global-install,
graph, or index files were changed by this review.

## Residuals

The fixture validates ABI/ownership and does not establish execution against a
real CPU/GPU/TPU backend. Full client-slice acceptance remains blocked by the
separate pending callback-factory abort-policy decision; this report does not
claim source equivalence or whole-slice acceptance.
