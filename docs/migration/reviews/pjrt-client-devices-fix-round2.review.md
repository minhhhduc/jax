# PJRT client devices fix-round-2 review

Review date: 2026-12-12.

Scope: commit `b17b766`, including the source-identical history repair at
`8027bb7` and provider-error validation at `f6b0790`. The implementation is
reviewed against the device contract (audited end offset 296), pinned JAX
revision `f89b64d60e936e8612f15d8d5dd0c0003d5007fb`, and the pinned XLA PJRT
header revision `97b8433b3ed82b78b742f751d2c7f510e5d78d25`.

## Previous findings

The prior P1 array-safety finding and both prior P2 evidence findings are
closed technically:

- `client_devices` accepts a null pointer only for count zero. For nonzero
  counts it checks null, checked `count * sizeof(pointer)`, the `isize` bound,
  pointer alignment, and checked end-address arithmetic before
  `from_raw_parts` (`jaxlib/pjrt_client.rs:1278-1310`). Each element is then
  checked for null. No array pointer is read on a native-error path because
  `call` returns before output handling.
- The real C fixture exports all 15 target slot offsets, all four skipped-slot
  offsets, API end/size/alignment, `PJRT_STRUCT_SIZE`, C `sizeof`/alignment,
  and 82 per-field `offsetof` probes. The Rust test invokes every probe and
  compares it with the Rust layout, including the 25-byte `bool` and 28-byte
  `int` tails. The assertions are in the executed
  `probes_match_pinned_abi_and_success_destroy` test.
- Fixture mode 29 exercises valid null/zero-sized strings and null/zero-count
  device arrays. Modes 31-37 independently write each device getter output
  and return a native error; the test checks the native error message for
  every getter. Modes 20-28 continue to cover malformed pointers, null
  outputs, description outputs, and error-before-output behavior.

## Remaining finding

### P2 - Provider error constructor accepts values outside the pinned callback enum

`PjrtKeyValueError::new` rejects code zero but accepts every other `i32`
(`jaxlib/pjrt_client.rs:426-435`). The callback then forwards that value
unchanged through the Rust `i32` ABI alias to C's `PJRT_CallbackError`, whose
argument is `PJRT_Error_Code` (`jaxlib/pjrt_client.rs:48`; pinned header
`jaxlib/native/xla/pjrt/c/pjrt_c_api.h:167-186,234-241`). The pinned enum's
valid values are exactly 0 through 16, with 0 meaning `OK`; consequently an
input such as 17, `i32::MIN`, or `i32::MAX` currently crosses the callback
boundary despite not being a valid provider error code. The focused test only
checks 0 rejection and code 7 acceptance, so it does not detect this gap.

This is distinct from native output handling: `NativePjrtErrorCode::Unknown`
preserves an unknown code returned by a native error query
(`jaxlib/pjrt_error.rs:430-475`) and should not be coerced. The pinned XLA
status helper confirms the distinction: known PJRT codes 0..16 are mapped in
`PjrtErrorCodeToStatusCode`, unknown values map to generic `UNKNOWN`, and
`StatusToPjRtError` returns a null pointer for an OK status
([pinned `pjrt_c_api_status_utils.cc`, lines 51-79, 132-154, 219-226](https://raw.githubusercontent.com/openxla/xla/97b8433b3ed82b78b742f751d2c7f510e5d78d25/xla/pjrt/c/pjrt_c_api_status_utils.cc)).
Thus the code-0 constructor check is necessary because a callback error
pointer alone is not a reliable representation of a provider failure, while
unknown *native outputs* remain diagnostic data. The constructor should either
reject all values outside 1..16 with an explicit construction error or accept
a typed known PJRT error-code input. It must not silently coerce unknown
inputs.

## Verified regressions and ownership

- The device-array count/alignment/range checks, zero-count/null semantics,
  `copy_bytes` zero-size/null semantics, and `mem::forget`/loader-lease
  ownership behavior remain intact.
- `Rc<PjrtClientInner>` still gives same-client native device pointers cache
  identity, retains the client for device metadata, and performs one native
  destroy on the final owner. The cache borrow is scoped to the lookup
  (`jaxlib/pjrt_client.rs:1328-1333`), so no `RefCell` guard is held across
  foreign calls or destruction. The final destroy keeps the API lease and
  callback state alive through error conversion.
- UTF-8/platform normalization, byte ownership, and metadata copying remain
  source-checked against the pinned JAX/C++ behavior. No CPU/GPU/TPU backend
  execution is claimed.
- The callback-factory null/abort behavior (Q06) remains a separate pending
  user policy gate. This review neither changes that policy nor treats the
  whole branch as accepted.

## Verification

Using MinGW `x86_64-w64-mingw32-gcc` for the real C fixture:

- `cargo test -p jaxlib --test pjrt_client_test -- --nocapture`: **14 passed**;
  all 14 focused tests ran, including the child-process lease and fatal
  destroy checks.
- `cargo test -p jaxlib --lib`: **1 passed**.
- `cargo clippy -p jaxlib --test pjrt_client_test -- -D warnings`: passed.
- `cargo clippy -p jaxlib --lib --tests -- -D warnings`: passed.
- `cargo fmt --all -- --check`: passed.

No production, Cargo, native artifact, Python, backend, graph, or index files
were changed. Existing review artifacts were preserved. GitNexus/Rust-index
freshness remains unavailable/stale, so no graph impact claim is made.

## Residuals

The P2 provider-input enum validation gap above is actionable. The pending
callback-factory policy remains unresolved, and real backend execution and
whole-branch/source-equivalence acceptance remain unclaimed.
