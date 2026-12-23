# PJRT client devices fix-round-3 review

Review date: 2026-12-12.

Scope: commit `cdbf12f`, following the prior device reviews of `c4c768f`,
`771267c`, and `b17b766`. Authorities remain the device contract (audited
end offset 296), pinned JAX revision `f89b64d60e936e8612f15d8d5dd0c0003d5007fb`,
and pinned XLA PJRT header revision `97b8433b3ed82b78b742f751d2c7f510e5d78d25`.

## Provider-code finding status

The prior P2 input-validation finding is fixed. `PjrtKeyValueError::new`
accepts only codes `1..=16` and rejects every other `i32` before any callback
factory can be reached (`jaxlib/pjrt_client.rs:422-438`). The executed unit
test covers:

- every valid code `1..=16`, preserving each code and message;
- success code `0`, preserving its rejected code/message; and
- `i32::MIN`, `-1`, `17`, and `i32::MAX`, preserving each rejected raw code
  and message through `InvalidCode`.

This constructor test is independent of the loaded C fixture, so invalid input
is rejected before foreign callback-factory interaction. The separate factory
test uses valid code 7. There is no silent input coercion.

Unknown *native output* error codes remain distinct and unchanged:
`NativePjrtErrorCode::Unknown(i32)` retains the producer value and its raw
diagnostic representation (`jaxlib/pjrt_error.rs:430-475`).

## Device review status

No technical findings remain in the bounded client/device surface:

- Array validation still checks nonzero null, checked byte count and `isize`
  bounds, alignment, and checked end address before `from_raw_parts`; count
  zero with a null pointer remains a valid empty result.
- The real fixture and executed test still cover all 15 target slots, four
  skipped slots, API end/size/alignment, record sizes and alignments, and all
  82 per-field `offsetof` probes, including the 25-byte bool and 28-byte int
  tails.
- Valid zero/null outputs and every device getter's native-error-before-output
  path remain exercised (mode 29 and modes 31-37, alongside modes 20-28).
- Device cache identity, shared client ownership, metadata after outer-client
  drop, one final destroy, loader/DSO lease retention, and cache-borrow scope
  remain intact. No cache guard is held across foreign calls or destruction.

## Verification

The real C fixture was compiled with MinGW
`x86_64-w64-mingw32-gcc`:

- `cargo test -p jaxlib --test pjrt_client_test -- --nocapture`: **14 passed**.
- `cargo test -p jaxlib --lib`: **1 passed**.
- `cargo clippy -p jaxlib --test pjrt_client_test -- -D warnings`: passed.
- `cargo clippy -p jaxlib --lib --tests -- -D warnings`: passed.
- `cargo fmt --all -- --check`: passed.

Only this review document was added; no production, Python, backend, graph,
index, commit, or push changes were made. Prior review artifacts were
preserved.

## Bounded residuals

The bounded technical client/device implementation is accepted by this review.
The Q06 native callback-factory null/abort policy remains pending user
decision and is not treated as accepted or deactivated. Real CPU/GPU/TPU
backend execution and the broader thread-safe array frontier remain outside
this bounded review; source equivalence and whole-branch integration are not
claimed.
