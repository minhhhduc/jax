# Core IR identity/provider fix round-1 re-review

Status: superseded by the final round-2 re-review of fix commit `78ba7bf`;
the two interim P1 findings are closed there. This round reviewed fix commit
`4dadb70` on `work/core-ir` against the pinned JAX 0.12.1 source at
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`.

The upstream source was checked directly at `jax/jax/_src/core.py` (Var and
DropVar 490-519; AbstractValue 1781-1859) and `jax/jax/_src/flattree.py`
(FlatTree.unflatten 109-121 and flatten 304-306). The primary Rust GitNexus
index does not include this worktree branch, so no Rust graph claim is made
and no graph/index state was changed.

## Disposition of the prior findings

### Resolved: DropVar base-typed pretty-print

`Var::pretty_print` now checks `is_drop_var()` before consulting the naming
context (`src/_src/core.rs:464-472`), so `DropVar::as_var()` returns `_` just
like the source dynamic override. The focused test now asserts the correct
base-typed result.

### Resolved: identity-preserving AbstractValue defaults

`AbstractValueRef` owns the shared `Arc` handle, and weak-type/manual-axis
no-ops, normalization, and `lo_ty` clone that handle (`src/_src/core.rs:203-264`).
Provider hooks return `Some` only for metadata-changing overrides. The new
pointer-identity tests cover all source self-defaults; a provider cannot turn
a no-op into `Arc::new(self.clone())` through this boundary.

The base `update_manual_axis_type` hook defaults to `None`, so the source
no-op returns the existing handle. A concrete override is invoked only by an
explicit `AbstractValueRef::update_manual_axis_type` call; `normalize` and
`strip_weak_type` do not invoke it unexpectedly.

### Partially resolved: flatten-tree provider boundary

The old plain-vector aliases are gone. `FlatTreeProvider` is an explicit
provider boundary, and `lower_val2` correctly calls `lower_val` before
provider `flatten`, preserving provider-owned metadata.

#### P1 - `raise_val2` skips the aval's `raise_val` operation

- Rust: `src/_src/core.rs:321-327`.
- Source: `jax/jax/_src/core.py:1855-1856`.
- Trigger: a concrete aval overriding `raise_val`, called through
  `raise_val2`, with a provider that successfully unflattens the flat tree.
- Impact: Rust returns `provider.unflatten(values)` directly and never calls
  `self.raise_val(...)`. Custom aval validation/transformation is skipped, and
  the default one-value arity check is bypassed. The current test only checks
  the provider's returned count, so it cannot detect this omission.
- Suggested fix: make `FlatTreeProvider::unflatten` return the unpackable
  sequence of `CoreIrValue`s (or an equivalent typed sequence), then pass that
  sequence to `self.raise_val` after unflattening. Preserve provider-first,
  aval-second error/order semantics; do not have the provider perform the
  aval's raise operation.

No native PyTree algorithm was introduced: the provider remains an explicit
boundary and owns tree metadata/behavior.

### Resolved: required override error class and message

`CoreIrError::NotImplemented` now displays exactly `must override` and
`source_class()` reports `NotImplementedError` (`src/_src/core.rs:32-55`).
The method remains structured metadata without contaminating source text.

### Partially resolved: `raise_val` ValueError boundary

The result is now a typed ValueError-family error with source class metadata,
and the zero-value message is correct. One diagnostic remains wrong:

#### P1 - Too-many-values unpacking message includes an extra `got N`

- Rust: `src/_src/core.rs:115-127`; regression assertion at
  `tests/core_ir_test.rs:232-238`.
- Source: `jax/jax/_src/core.py:1826-1828`, the `val, = vals` unpacking
  operation.
- Trigger: `raise_val` with two or more values.
- Impact: the CPython tuple-unpack diagnostic is
  `too many values to unpack (expected 1)`, while Rust emits
  `too many values to unpack (expected 1, got 2)`. Exact diagnostics and
  tests/classifiers that compare the source message still diverge.
- Suggested fix: omit `, got {values.len()}` for the too-many branch and add
  a two-value regression. Keep the zero-value `expected 1, got 0` branch.

### Resolved: fallible naming and short representation protocols

`VarNameContext::var_name`, `AbstractValue::str_short`, and `try_repr` now
return typed `SourceError` values with class/message/cause preservation
(`src/_src/core.rs:130-138, 377-380, 464-484`). The DropVar path avoids
context lookup. `Debug`/`Display` necessarily use `fmt::Result`; their
fallback is explicitly marked as `<repr error: ...>`, while callers needing
source failure semantics can use `try_repr`, so the failure is not silently
reported as a normal representation.

### Resolved: `gensym!` parity and hygiene

`src/macros/_src/core.rs` now provides a zero-argument `$crate` forward and
re-exports it. The focused macro test confirms the function and macro forms
share the constructor behavior.

### Resolved: aval replacement lock lifetime

`set_aval` uses `mem::replace` under the write lock and drops the old handle
after the guard is released (`src/_src/core.rs:437-450`). The reentrant-drop
regression observes successful access after teardown, and the old direct
assignment pattern would fail that observation. No new lock-held provider
drop or safe-path panic was found.

## Verification

- `cargo test --test core_ir_test` — 10 passed.
- `cargo test --test core_shape_test` — 23 passed.
- `cargo clippy --test core_ir_test -- -D warnings` — passed.
- `cargo clippy --test core_shape_test -- -D warnings` — passed.
- `cargo fmt --all -- --check` — passed.
- `cargo test` — passed, including all integration tests and doctests.

The remaining acceptance blockers in this slice are the two P1 findings:
`raise_val2` must invoke the aval's `raise_val`, and the too-many-values
unpacking text must omit `got N`. Native/metadata worktrees and the stale
primary Rust GitNexus index were outside this re-review; no unrelated native
fixture pipeline was run.
