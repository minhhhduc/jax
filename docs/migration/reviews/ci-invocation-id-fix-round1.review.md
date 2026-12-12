# CI invocation-ID Windows randomness fix review

Review date: 2026-12-11.

Scope: the frozen round-1 fix in
`ci/utilities/generate_invocation_id.rs` and its focused tests. This is a
follow-up to `ci-invocation-id.review.md`, limited to the Windows NTSTATUS
boundary, the unchanged UUID byte path, and the CLI/function-macro behavior;
it is not a native backend or whole-CI completion review.

## Findings

No remaining actionable defects found in the bounded fix.

`classify_bcrypt_status` now uses the required NTSTATUS success rule
(`status >= 0`), and tests cover zero, a positive informational value, and a
negative failure. The real `BCryptGenRandom` path calls that same classifier,
so the positive-status behavior is not a separate test-only rule. The 16-byte
buffer remains unchanged by status classification, and generation returns
before UUID masking/formatting when the source fails.

Negative statuses are retained by `BcryptNtStatusError` as their signed `i32`
value and stable eight-digit hexadecimal spelling. They are wrapped through
`io::Error::other`, preserving the typed source cause without passing an
NTSTATUS to `io::Error::from_raw_os_error` or Win32 error formatting. The
source wording is adapted as the typed display
`BCryptGenRandom() failed (NTSTATUS 0x...)`, retaining CPython's
`RuntimeError`-equivalent cause and adding the exact status for diagnostics.
The CLI only formats this typed chain for its stderr failure line; it does not
manufacture a UUID or alter the random bytes after failure.

The FFI signature, null algorithm handle, writable pointer, `ULONG` length,
system-preferred-RNG flag, synchronous buffer lifetime, and unsafe comments
remain correct. The injectable classifier/source seam supports deterministic
status and byte tests, while the production generator still uses the real OS
source. The function-like macro remains a single hygienic `$crate` forward.

## Verification

- `cargo test --test generate_invocation_id_test`: **10 passed**.
- `cargo clippy --test generate_invocation_id_test -- -D warnings`:
  **passed**.
- `rustfmt --edition 2024 --check ci/utilities/generate_invocation_id.rs
  tests/ci/utilities/generate_invocation_id_test.rs`: **passed**.
- `cargo test --bin generate_invocation_id`: **passed** (zero unit tests).
- Actual Windows CLI smoke: exit **0**, one 36-character lowercase UUIDv4
  line, no stderr.

The previous six-test real OS smoke remains covered, and the new injected
tests do not claim to simulate a real BCrypt failure. Unix `/dev/urandom`
execution was not run or claimed on this Windows host; its `read_exact` and
error-propagation path remains source-inspected only. The Microsoft BCrypt and
NTSTATUS references recorded in the original review remain the ABI evidence.
No production, Cargo, graph, or index changes were made by this review.
