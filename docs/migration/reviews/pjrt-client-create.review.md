# PJRT client create/destroy review

Review date: 2026-12-12.

Scope: commit `9e7dc58051c82fcb9198ca840a6c4d840171b3a4`, covering
`jaxlib/pjrt_client.rs`, the loader lease changes in `jaxlib/pjrt_loader.rs`,
the pinned PJRT header, and the real C fixture/tests. This is a bounded
client-create/destroy review; plugin registry, backend selection, device APIs,
and later PJRT operations remain outside scope.

## Findings

### P1 — Callback failures become successful callbacks when the native error factory is missing

- Locations: `jaxlib/pjrt_client.rs:573-590`, and the outer panic fallbacks at
  `jaxlib/pjrt_client.rs:593-596`, `651-657`, and `707-710`.
- Trigger: a native callback supplies a null `callback_error` pointer, a null
  function pointer through that pointer, or a callback-error factory that
  returns null (including an allocation failure). Any provider error, invalid
  argument, or caught provider panic then returns a null `PJRT_Error*`.
- Consequence: PJRT uses a null returned error to mean success. A failed get or
  put can therefore be reported as success, with get output fields unset, and
  the native client can continue with invalid/missing key-value state. The
  `catch_unwind(...).unwrap_or(null)` paths have the same fail-open result.
  This violates the client contract's requirement that null error-factory and
  `PJRT_Error_Code_OK` cases not silently become success.
- Minimum fix: fail closed when an error cannot be materialized (for example,
  abort with a diagnostic after validating the callback-error pointer and after
  a null factory result), or introduce a documented native-compatible error
  object owned and destroyed by the same PJRT API. Do not return null from a
  provider-failure path. Add fixture cases for null factory and provider code
  `PJRT_Error_Code_OK`, asserting the native callback observes an error rather
  than success; use the SDK typedef/signature directly in those cases.

### P2 — Zero options passes a dangling non-null `create_options` pointer

- Location: `jaxlib/pjrt_client.rs:532-536`.
- Trigger: call `PjrtClient::create` with `options.is_empty()`.
  `EncodedNamedValues::new` leaves an empty `Vec`, and `Vec::as_ptr()` is used
  even though its count is zero.
- Consequence: the pinned contract requires a null record pointer for zero
  options. Most implementations ignore the pointer when `num_options == 0`,
  but a native implementation that validates pointer/nullability can reject
  the call or inspect a dangling address.
- Minimum fix: set `create_options` to `ptr::null()` when the encoded record
  list is empty, and add a C-fixture assertion that zero count is accompanied
  by a null pointer.

### P2 — The real fixture tests do not prove the required fatal-destroy result

- Locations: `jaxlib/tests/pjrt_client_test.rs:263-286` and
  `jaxlib/native/tests/pjrt_client.c:215-225`.
- Trigger: the child test only checks `!child.success()` after setting destroy
  mode 6. Any unrelated child panic, loader failure, or early test failure
  satisfies the assertion; it does not verify that the fixture's destroy slot
  ran, that the returned message was `destroy failed`, or that the expected
  destroy/error counters changed.
- Consequence: the source-critical `MakeClientDeleter` behavior (one actual
  destroy call, conversion of the returned error, and fatal diagnostic) can
  regress while this test remains green.
- Minimum fix: have the child/fixture emit an unambiguous marker containing
  the destroy-call count and message (or capture and assert stderr plus a
  fixture-written counter marker) and have the parent assert those values,
  while still requiring a non-success exit. The test must exercise the actual
  C destroy slot, not merely a failed child process.

### P2 — Forgotten-client lease test does not demonstrate that the DSO remains callable

- Location: `jaxlib/tests/pjrt_client_test.rs:349-373`.
- Trigger: after `mem::forget(client)` and `drop(loader)`, the child simply
  exits successfully. The test does not make a post-drop call through a
  function pointer/retained client activity that would fail if the DSO had
  been unmapped, and it has no unload/lease marker.
- Consequence: the `Rc` strong lease implementation is source-plausible, but
  the acceptance test can pass even if loader drop unmaps the library. A
  second `LoadLibrary` inspector would mask that defect and is not an
  acceptable proof.
- Minimum fix: make the pinned fixture perform an observable callback/native
  activity after loader drop using the original loaded module/function state,
  or add a fixture-side lease probe that fails if its code/data is no longer
  mapped. Assert that result from the child without opening an extra inspector
  handle.

### P2 — ABI probe exports are unused and several required negative paths are absent

- Locations: fixture probes at `jaxlib/native/tests/pjrt_client.c:278-292`,
  and the tests at `jaxlib/tests/pjrt_client_test.rs:167-189` and
  `303-347`.
- Trigger: the tests hard-code Rust values `136`, `88`, and `24` rather than
  calling the fixture's C probe exports. They also do not compare the C
  get/try-get/put argument sizes, do not exercise the null destroy slot, and
  do not cover try-get/put provider-error paths or an SDK `OK` callback-error
  code. The fixture's `value_deleter` counter is defined but never installed
  or asserted.
- Consequence: a Rust/C layout drift, a null destroy slot regression, or a
  callback/deleter ownership regression can remain hidden while the focused
  suite passes. The current fixture verifies the get success/error shape and
  successful destroy, but not the full contract promised by
  `pjrt-client-create.md`.
- Minimum fix: call and compare every C ABI probe (including the `136/88/24`
  values and all callback record sizes), exercise both null operation slots,
  add try-get/put error and code-OK factory cases, and record/assert exactly
  one deleter invocation for each returned value. Keep the callback-error
  declaration sourced from `PJRT_CallbackError` rather than an independently
  cast ABI.

## Verified bounded behavior

The implementation does correctly bind the pinned create/destroy slots at
120/128 through byte 136, uses 88-byte create and 24-byte destroy records,
initializes all callback fields, converts a create error before inspecting the
client output, rejects null success output, and performs one fatal destroy call
without retry. The `Rc`-backed loader lease and non-`Send`/non-`Sync` client
shape retain the DSO and callback state through normal destruction and
`mem::forget` at the source level. The callback value allocation has an
explicit header and reconstructs the same `Layout` for its deleter; empty
values and overflow are handled without a `Vec`-capacity/deallocator mismatch.

## Verification

- `cargo test -p jaxlib --test pjrt_client_test -- --nocapture`: **8 passed**
  on Windows with the MinGW fixture compiler.
- `cargo clippy -p jaxlib --test pjrt_client_test -- -D warnings`: **passed**.
- `cargo fmt --all -- --check`: **passed**.
- `cargo test -p jaxlib --lib`: **1 passed**.
- `cargo test -p jaxlib --tests --no-run`: **passed**.

The pinned header in this checkout is the PJRT C API at XLA revision
`97b8433b3ed82b78b742f751d2c7f510e5d78d25`; the JAX source baseline is
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`. Direct header/fixture/source
inspection was used. The connected GitNexus service did not expose the
project's `rust-jax` repository; the local Rust guard is for an earlier
checkpoint (`94f1982eca7297155c984d84190ddef71deb9ccb`), so no current Rust
graph freshness or impact claim is made. No source, Cargo, graph, or index
files were changed by this review.

## Follow-up status: commit `10ae143`

The follow-up resolves all four P2 findings: zero-option calls now pass a null
`create_options`, C offset/size probes and null operation slots are exercised,
try-get/put/error/deleter coverage is present, fatal destroy tests assert the
fixture marker, and the forgotten-client child calls a symbol resolved from the
original module after loader drop without an inspector handle. It also accepts
and releases a non-null destroy error whose converted code is `OK`, while
retaining fatal behavior for non-OK codes.

The initial P1 fail-open path is technically changed to fail closed by aborting
on null/missing callback-error factories, null materialization, callback panic,
or malformed callback records. The fixture covers these paths and the SDK
typed `PJRT_Error_Code_OK` case. However, the pinned PJRT header defines the
callback ABI but does not define a process-abort policy for a malformed or
missing error factory. Root has asked the user to choose this handling under
R19. This remains a pending acceptance gate, not a source-equivalence claim;
the full client slice must not be deactivated until the user decision is
recorded.
