# Core IR identity/provider fix round-2 re-review

Status: final re-review of commit `78ba7bf` on `work/core-ir`, against pinned
JAX 0.12.1 at `f89b64d60e936e8612f15d8d5dd0c0003d5007fb`. The original review
and round-1 re-review now point to this document.

The upstream source was checked directly at `jax/jax/_src/core.py` (Var,
DropVar, and AbstractValue 490-519 and 1781-1859) and
`jax/jax/_src/flattree.py` (unflatten 109-121 and flatten 304-306). The
primary Rust GitNexus index does not include this worktree branch; no graph or
index state was changed.

## Final disposition

All eight findings from the original review are closed.

- `DropVar::as_var()` preserves the drop predicate, and base-typed
  `Var::pretty_print` returns `_` before consulting the naming context.
- `AbstractValueRef` owns the identity-bearing `Arc`; source self-defaults
  return that exact handle, while explicit provider hooks are reserved for
  metadata-changing overrides. The base manual-axis no-op returns the handle
  without an unexpected secondary hook call from normalization.
- `raise_val2` now calls `FlatTreeProvider::unflatten` first and then the
  aval's virtual `raise_val`; `lower_val2` still calls `lower_val` before
  provider `flatten`. The provider owns the typed leaf sequence and metadata;
  no native PyTree algorithm was invented.
- Required override errors preserve the `NotImplementedError` class metadata
  and exact `must override` text.
- `raise_val` preserves both source unpacking branches: zero values report
  `not enough values to unpack (expected 1, got 0)`, while two or more report
  `too many values to unpack (expected 1)`.
- Naming and short-repr paths are fallible and retain source error
  class/message/cause. `try_repr` exposes the typed failure. Standard
  `Debug`/`Display` formatting uses the explicitly marked `<repr error: ...>`
  diagnostic fallback because `fmt` cannot return a source error; it does not
  silently present that fallback as a normal repr.
- `gensym!` is a hygienic `$crate` forward to the shared function.
- `set_aval` releases the write lock before dropping the old provider, with a
  reentrant-destruction regression covering the ordering.

### `raise_val2` dispatch and error order

The final implementation at `src/_src/core.rs:320-327` stores the provider
leaf sequence, propagates provider failure with `?`, and only then invokes
`self.raise_val(&values)`. `RaiseAval` in the focused regression records the
order `unflatten`, `raise_val`; the failing-provider case records only
`unflatten`, proving zero aval calls after provider failure. This also means
aval-specific overrides and default arity validation are no longer bypassed.

### Arity diagnostics

`src/_src/core.rs:115-126` now emits the exact distinct zero-value and
too-many-value messages, and `tests/core_ir_test.rs:262-279` checks both
branches. No Python runtime or Python oracle was used.

## Verification

- `cargo test --test core_ir_test` — 11 passed.
- `cargo test --test core_shape_test` — 23 passed.
- `cargo clippy --test core_ir_test -- -D warnings` — passed.
- `cargo clippy --test core_shape_test -- -D warnings` — passed.
- `cargo fmt --all -- --check` — passed.
- Full `cargo test` was previously run successfully on the preceding fix
  commit; this round changed only the focused core IR flatten/arity paths and
  the focused checks above were rerun independently.

The final core-IR identity/provider findings are accepted. Broader native,
metadata, and integration gates remain outside this worktree review, and the
Rust GitNexus branch index remains intentionally unrefreshed.
