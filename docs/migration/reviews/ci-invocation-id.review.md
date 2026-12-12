# CI invocation-ID utility review

Review date: 2026-12-11.

Scope: the pinned `jax/ci/utilities/generate_invocation_id.py`, its Rust CLI
in `ci/utilities/generate_invocation_id.rs`, focused tests, Cargo binary/test
entries, and the function-like macro. The source utility is outside the JAX
Python package baseline; this review covers the required Python-free CLI
behavior and native OS-randomness boundary only.

## Findings

### P1 — Windows BCrypt NTSTATUS handling is not source-correct

- Rust: `ci/utilities/generate_invocation_id.rs:79-94`.
- Trigger: `BCryptGenRandom` returns a nonzero informational/success NTSTATUS,
  or returns a failure NTSTATUS whose numeric value is not a Win32 error code.
- Consequence: `status == STATUS_SUCCESS` rejects every successful NTSTATUS
  other than zero, although Windows' `NT_SUCCESS`/`BCRYPT_SUCCESS` contract
  treats all nonnegative statuses as success. On failure,
  `io::Error::from_raw_os_error(status)` interprets the NTSTATUS as a Win32
  `GetLastError` value; its rendered message can therefore be unrelated to
  the BCrypt failure and the CLI does not preserve an explicit NTSTATUS/source
  class in its diagnostic.
- Suggested fix: test `status >= 0` (the `NT_SUCCESS` condition), and map a
  negative status to a dedicated Windows-randomness error that retains the
  signed status (preferably with a stable hexadecimal representation) instead
  of passing it to Win32 error formatting. Keep the generic I/O path for Unix
  and document the resulting CLI error class/text. Add an injected Windows
  status seam if needed; an injected byte-source failure alone cannot prove
  this FFI contract.

Microsoft documents `BCryptGenRandom` as returning `NTSTATUS` and the system
  preferred RNG flag requiring a null algorithm handle; its NTSTATUS guidance
  defines success as the nonnegative range. CPython 3.12's corresponding
  `win32_urandom` calls `BCRYPT_SUCCESS(status)` and treats a failing status
  as a Windows randomness failure. References: [BCryptGenRandom](https://learn.microsoft.com/en-us/windows/win32/api/bcrypt/nf-bcrypt-bcryptgenrandom),
  [Microsoft NTSTATUS success rules](https://learn.microsoft.com/en-us/windows-hardware/drivers/kernel/ntstatus-values),
  and [CPython 3.12 `bootstrap_hash.c`](https://raw.githubusercontent.com/python/cpython/v3.12.0/Python/bootstrap_hash.c#L41-L62).

## Verified behavior and bounded non-findings

- The FFI declaration has the expected Windows calling convention and
  parameter shapes: nullable algorithm handle, writable byte pointer, `ULONG`
  length, and `BCRYPT_USE_SYSTEM_PREFERRED_RNG == 0x2`. The unsafe block
  documents the synchronous buffer lifetime and length conversion; no native
  handle is allocated, so no cleanup path is missing.
- Unix opens `/dev/urandom` and uses `read_exact` for the requested bytes,
  propagating open/read errors without a fallback PRNG or network source. Unix
  execution was not claimed or verified on this Windows host.
- Generation reads one fresh 16-byte buffer per call, masks only the RFC 4122
  version-4 and variant-10 bits, preserves all other bits, and formats exactly
  36 lowercase hexadecimal/hyphen characters. The Rust `String` is the
  documented adaptation of Python's UUID object's string conversion.
- `run_with` writes exactly one UUID line to stdout with no stderr and returns
  exit code 0 on success. A Windows smoke test and the actual binary were run
  on this host: the focused OS-source test passed, and `cargo run --bin
  generate_invocation_id` returned exit 0 with a 36-character UUIDv4 line and
  no stderr. The injected failure test proves propagation through the shared
  core, not real RNG failure behavior.
- The function-like macro makes one `$crate` call to the shared generator;
  its hygiene against a caller-local shadow is tested. No dependency,
  Python runtime, native import, fallback entropy source, or fake installed
  version was introduced.

## Verification

- `cargo test --test generate_invocation_id_test`: **6 passed**.
- `cargo clippy --test generate_invocation_id_test -- -D warnings`:
  **passed**.
- `rustfmt --edition 2024 --check ci/utilities/generate_invocation_id.rs
  tests/ci/utilities/generate_invocation_id_test.rs`: **passed**.
- Actual Windows CLI smoke: exit **0**, one 36-character lowercase UUIDv4
  line, no stderr.

The upstream checkout is JAX 0.12.1 at
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`. Direct source inspection and the
author handoff were used; no project graph/index was refreshed or changed.
The Rust index is stale after current edits. The Windows NTSTATUS finding is
independent of that graph limitation and should be fixed before bounded
completion of this utility.

Verdict: **needs-fix** for the Windows NTSTATUS success test and failure
diagnostic mapping; Unix source handling, UUID formatting, CLI success path,
and macro forwarding are otherwise accepted within the stated boundary.
