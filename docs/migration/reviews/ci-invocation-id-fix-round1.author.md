# `ci/utilities/generate_invocation_id.py` round-1 fix report

The P1 Windows randomness finding is addressed in the existing source-shaped
CLI and focused tests.

- `BCryptGenRandom` now uses the Windows `NT_SUCCESS` rule: every signed
  nonnegative `NTSTATUS`, including informational values, is success.
- Negative statuses are retained in the typed `BcryptNtStatusError` source,
  including their exact signed value and stable eight-digit hexadecimal
  spelling. They are never passed to `io::Error::from_raw_os_error`, which
  would incorrectly interpret an NTSTATUS as a Win32 error code.
- The real FFI call and the pure `classify_bcrypt_status` seam share the same
  status decision. Tests cover zero, positive informational, and negative
  statuses, preservation of the random byte buffer, and retention of the
  typed source cause through the existing Rust error chain.
- The UUID generation path remains unchanged: one 16-byte OS-random buffer is
  generated, only the RFC 4122 version/variant bits are masked, and failure
  returns before any UUID formatting. The deterministic failure test remains
  separate from proof of a real BCrypt failure; the actual Windows CLI and OS
  source smoke are rerun on the Windows host.

The Rust error chain adapts CPython 3.12's Windows `RuntimeError` category
and `BCryptGenRandom() failed` wording by retaining that wording as the typed
source display and adding the exact NTSTATUS value. It does not fabricate a
Win32 diagnostic or claim byte-source failure injection is an FFI proof.

## Verification

- `cargo test --test generate_invocation_id_test`: 10 passed.
- `cargo clippy --test generate_invocation_id_test -- -D warnings`: passed.
- `cargo fmt --all -- --check`: passed.
- `cargo test --bin generate_invocation_id`: passed.
- Windows `cargo run --quiet --bin generate_invocation_id`: exit 0, one
  lowercase UUIDv4 line, no stderr.

No dependencies, Cargo entries, graph/index state, Unix runtime claims, or
other workers' files were changed by this fix.
