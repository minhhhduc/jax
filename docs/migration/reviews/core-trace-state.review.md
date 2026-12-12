# Core Trace state review

## Result

No actionable findings in commit `7742ab6dffbd127932b3bbe92e581c94d05cfa04`.
The candidate is accepted as the bounded identity/state slice described by
`docs/migration/contracts/core-trace-base.md`; it must not be treated as a
complete tracing implementation.

## Bounded acceptance

- `TraceRef::new_cyclic` constructs the owner and embedded `TraceBase` in one
  `Arc<O>` allocation (`src/_src/core.rs:978-985`). `TraceBase` stores a
  `Weak<O>` to that concrete owner, so `TraceWeak::upgrade` recovers the same
  identity rather than a separately allocated base object. The focused
  derived-owner test exercises this split-allocation failure mode.
- Cloning a `TraceRef` aliases the same allocation, while separate
  `new_cyclic` calls are distinct. Weak upgrade and expiry, including the
  final-strong-drop case, are exercised in
  `tests/core_trace_test.rs:100-153`.
- The initial state is valid with `requires_low == true`; both flags are
  shared through the owner aliases. `TraceOwner::invalidate` is an explicit
  override seam, and the derived fixture preserves validity to model the
  source cleanup override (`src/_src/core.rs:996-1008`, test lines 155-177).
- `repr` uses supplied source short-name metadata and custom-call diagnostics
  use supplied source type text, not `std::any::type_name` (`src/_src/core.rs:1025-1059`).
  The exact `NotImplementedError` class/messages are covered by the focused
  test.
- `full_raise` returns its input directly. `main` returns arbitrary
  `Arc<dyn Any>` tag values (including false and zero) without truthiness
  filtering, suppresses only `AttributeError`, and returns other provider
  errors with their original class/message/cause (`src/_src/core.rs:1012-1023`,
  test lines 225-286).
- `trace_new`/`trace_weak` are the shared function cores for the two bang
  facades; each macro input occurs once (`src/_src/core.rs:1095-1100`,
  `src/macros/_src/core.rs:77-85`). Receiver methods are not presented as
  missing macro APIs. The source `main` property remains explicitly active;
  no generic property macro or final dispatch ABI is claimed.

## Verification

Pinned source inspected: JAX 0.12.1 commit
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`, `jax/jax/_src/core.py:796-844`
and the `TraceTag` definition at `core.py:1277-1290`. The source contract was
read from the primary worktree's untracked
`docs/migration/contracts/core-trace-base.md`.

Checks run in this candidate worktree:

- `cargo test --test core_trace_test`: 7 passed.
- Core regression targets `core_jaxpr_test` (15), `core_jaxpr_util_test`
  (12), and `core_ir_test` (11): all passed.
- `cargo test --all-targets`: passed, including the 33-test `util_test`
  target and the 7-test Trace target.
- `cargo clippy --test core_trace_test -- -D warnings`: passed.
- `cargo clippy --all-targets -- -D warnings`: passed; Cargo emitted the
  pre-existing `unused dependency ndarray` warning, with no clippy failure.
- `cargo fmt --all -- --check` and `git diff --check`: passed.

The candidate worktree has no Rust GitNexus index; the primary Rust index is
stale and refresh is coordinator-owned. No graph/index state was changed and
no candidate index evidence is claimed. Upstream graph/source evidence was
used read-only and separately from Rust.

## Remaining active scope

The actual `stage_value`, `process_primitive`, and custom-call callback
payloads remain typed provider frontiers. Tracer/aval/Primitive dispatch,
TraceTag's eventual identity/equality adapter, context/TLS, leak checking,
native lowering, and concrete derived interpreters remain active. The review
does not claim those APIs, a final callback ABI, a property macro, or a
Python/native runtime bridge.
