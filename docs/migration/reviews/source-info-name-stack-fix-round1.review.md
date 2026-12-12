# Source-info NameStack fix re-review

Review date: 2026-12-12.

Scope: commit `d7f88100763289b7510577b66ce085690eb090be`, limited to the
`Scope`, `Transform`, `NameStack`, `new_name_stack`, and slice-provider
adaptation in `src/_src/source_info_util.rs` and its focused tests. This
re-review follows `source-info-name-stack.review.md` and checks the pinned JAX
0.12.1 source at `f89b64d60e936e8612f15d8d5dd0c0003d5007fb`.

## Finding (resolved in follow-up)

### P2 — A zero step still probes start and stop providers — resolved

- Location: `src/_src/source_info_util.rs:273-282`.
- Trigger: call `NameStack::slice_protocol` with a fallible `step` provider
  returning `0` and stateful `start` or `stop` providers. The implementation
  evaluates all three `source_index()` calls (`step`, `start`, `stop`) before
  entering `slice_values`, where the zero-step `ValueError` is finally
  produced.
- Consequence: later bound providers are called even though a zero step makes
  the slice invalid. This violates the required source-order short circuit:
  step conversion, immediate zero-step validation, then start and stop
  conversion. It is observable through side effects and can replace the
  required `slice step cannot be zero` result with a later provider error.
- Resolution: commit `470811f422acbd0044fc0ac01a7af0e766cac09a` now converts
  `step`, rejects zero through the shared source diagnostic, and only then
  probes `start` followed by `stop`. The new decisive-provider test uses
  erroring start/stop providers and verifies the event list is exactly
  `["step"]`; the existing nonzero order and step-error cases remain covered.

## Verified bounded behavior

The tuple representation fix is correct: empty, singleton, and multi-entry
stacks now use Python's tuple comma rules, and the existing tests cover single
and double-quote selection, Unicode, escaped newlines, and multiple entries.
The fallible path preserves the `step → start → stop` order for nonzero steps,
returns the original `SourceError` unchanged (including its class/message and
cause object), and shares the same arbitrary-precision normalization and
clamping core as the infallible/`BigInt` path. Reverse slices, huge bounds,
fresh immutable results, macro forwarding, and source integer-index omission
remain bounded/documented behavior. The integer-index overload is outside the
annotated slice-only Rust boundary and is not treated as a defect.

## Bounded subtree recommendation

Keep the `Scope`, `Transform`, `NameStack` (including `slice_protocol`), and
`new_name_stack` subtree active until the zero-step short-circuit and its
stateful regression test are added. After that focused fix and verification,
this bounded NameStack subtree is suitable for completion/deactivation. Do not
include `Traceback`, `SourceInfo`, thread-local context/TLS, context managers,
or native traceback adapters in that completion claim; those remain separate
active frontiers.

## Verification

- `cargo test --test source_info_util_test`: **11 passed**.
- `cargo clippy --test source_info_util_test -- -D warnings`: **passed**.
- `cargo test --test sourcemap_test`: **7 passed**.
- `cargo clippy --test sourcemap_test -- -D warnings`: **passed**.
- `cargo fmt --all -- --check`: **passed**.

Follow-up verification after `470811f422acbd0044fc0ac01a7af0e766cac09a`:

- `cargo test --test source_info_util_test`: **12 passed**.
- `cargo clippy --test source_info_util_test -- -D warnings`: **passed**.
- `cargo fmt --all -- --check`: **passed**.

The upstream source was read directly at
`jax/jax/_src/source_info_util.py:84-133`; the Rust contract and prior review
were also inspected. The connected Rust GitNexus index is not used as current
proof for this branch; no graph/index refresh or source/Cargo changes were
made. No Python execution was used.
