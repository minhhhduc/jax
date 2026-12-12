# `core.clean_up_dead_vars` review

Status: no actionable findings in `f18f138d48b4e108629a7b860a9c2bc08d608e12` (2026-12-12).

## Scope and source

Reviewed the bounded Rust translation in `src/_src/core.rs` against the pinned
`jax/jax/_src/core.py:4444-4451`, together with the new contract evidence,
macro forwarding, all `CoreIrError` construction/matching sites, and the
focused regression tests. The source operation is:

```python
for v in {v for v in eqn.invars if not isinstance(v, Literal)}:
  if last_used[v] is eqn:
    del env[v]
```

## Findings

No actionable findings.

The implementation snapshots only `Atom::Var` values while holding the
equation input read guard, ignores literals, and deduplicates through
`HashSet<Var>`. Set iteration is deliberately unordered; the translation does
not introduce a sorted-order claim. It uses `JaxprEqn::is_same` for Python
`is` semantics, so only the exact mapped equation removes an environment
entry. `None` and a different equation retain their entries. `shift_remove`
preserves the relative order of surviving `IndexMap` entries. Missing
`last_used` and missing environment entries return a payload-bearing
`CoreIrError::KeyError` retaining the original `Var` identity; prior removals
remain in place, with no rollback.

The input guard is explicitly dropped before `shift_remove`, and therefore
before any removed environment value can be dropped. The `DropProbe` test
(`clean_up_releases_equation_input_lock_before_dropping_environment_value`)
acquires the equation write lock from `Drop`; it would fail/deadlock under the
old held-guard ordering and passes here.

`CoreIrError::KeyError` maps to `SourceErrorClass::KeyError`. Ordinary Rust
`Display` intentionally returns only the non-fallible convenience text
`KeyError`; source-facing diagnostics use `try_source_message`, which lazily
calls `Var::try_repr` and propagates an aval-provider `SourceError` rather
than inventing a fallback representation. Existing `CoreIrError` constructors,
source-class forwarding, `JaxprError` wrapping, and exhaustive matches were
checked; no unhandled variant match was found. The cleanup macro forwards all
three expressions once through `$crate`, with the expression-once regression
passing.

## Verification

In the cleanup worktree (`f18f138`, based on accepted `11b6eb0`):

- `cargo test --test core_jaxpr_util_test`: 10 passed;
- `cargo test --test core_jaxpr_test`: 15 passed;
- `cargo test --test core_ir_test`: 11 passed;
- `cargo clippy --test core_jaxpr_util_test --test core_jaxpr_test --test core_ir_test -- -D warnings`: passed;
- `cargo fmt --all -- --check`: passed;
- `git diff --check`: passed.

The commit changes only the core implementation, its macro, focused tests,
and author contract; this review adds only this review artifact.

## Graph and residual scope

The repository Rust GitNexus registry identifies the fresh primary index at
`70c6677065235f3948f053a4443c08f242ba9026` (300 files, 6480 nodes); the
cleanup worktree commit is not indexed. The connected GitNexus listing did
not expose this Rust repository, and the connected depgraph store reported a
mismatched all-active revision, so neither was used as completion evidence.
No graph, index, Python, production, merge, or commit mutation was performed.

The broader source callers (including checkify, program-order, and the Pallas
interpreter) remain outside this bounded review, as do full-workspace tests and
any policy beyond the verified equation-lock/value-drop ordering. Those are
the remaining integration risks.
