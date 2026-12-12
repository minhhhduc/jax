# `core.last_used` review

## Result

No actionable findings in commit `11b6eb0` (`Implement core last-used
mapping`). The Rust implementation matches the pinned JAX algorithm and the
identity/aliasing adaptation is explicit and tested.

## Contract checks

- The pinned source is `jax/jax/_src/core.py:4434-4442` at JAX 0.12.1,
  `f89b64d60e936e8612f15d8d5dd0c0003d5007fb`. Rust seeds an insertion-ordered
  `IndexMap` from non-literal output variables, preserving output order and
  duplicate-key first positions (`src/_src/core.rs:979-988`).
- Equations are traversed in reverse and each equation's inputs in forward
  order. `IndexMap::entry(...).or_insert_with(...)` records the first reverse
  read and protects an output-seeded `None` from later uses
  (`core.rs:990-1005`). Literals are filtered; `DropVar` is represented as a
  `Var` and therefore remains a valid key. Jaxpr inputs that are never read do
  not enter the map.
- `JaxprEqn` has a private identity token independent of all field handles.
  `new` and `replace` allocate fresh tokens, while derived `Clone` aliases the
  token (`core.rs:862-905, 936-968`). Existing getter and replacement sharing
  behavior is unchanged: default replacement still aliases the existing
  invars/outvars/params/effects/source-info/context handles.
- No value equality for `JaxprEqn` was introduced. `is_same` uses only the
  identity token, which is the required source-`is` adapter for future
  `clean_up_dead_vars` consumers. The `clean_up_dead_vars` translation remains
  outside this bounded slice.
- The function-like macro is a single `$crate` forward and evaluates its
  argument once (`src/macros/_src/core.rs:47-54`); the regression test covers a
  side-effecting expression.

## Dependency check

`indexmap = "2.14.2"` is the only manifest addition. `Cargo.lock` adds only
the direct root-package exposure; the already-resolved `indexmap 2.14.2`
package and its transitive dependencies were not upgraded. `cargo tree -i
indexmap@2.14.2` confirms the root and existing macro-toolchain paths share the
same locked package.

## Verification

All checks ran without executing Python:

- `cargo test --test core_jaxpr_util_test`: 3 passed.
- `cargo test --test core_jaxpr_test`: 15 passed.
- `cargo test --test core_ir_test`: 11 passed.
- `cargo clippy --test core_jaxpr_util_test --test core_jaxpr_test
  --test core_ir_test -- -D warnings`: passed.
- `cargo fmt --all -- --check`: passed.
- `git diff --check`: passed.

The focused regressions cover output seeding and duplicate outputs, reverse
last-read selection, literal filtering, absent unused inputs, clone-versus-
replace identity, unchanged field sharing, and macro single evaluation.

## Graph and impact evidence

- Local upstream GitNexus metadata records repository `jax` at the pinned
  commit with 1,816 files, 65,337 nodes, and 170,934 edges. The local
  depgraph source node and callers for `jax/jax/_src/core.py::last_used` were
  inspected. No graph state was changed.
- The project Rust GitNexus registry is indexed at primary commit
  `70c6677065235f3948f053a4443c08f242ba9026` on branch
  `work/jax-0.12.1-port`; this worktree is commit `11b6eb0`, so the Rust index
  does not include this branch. The connected GitNexus service exposes no
  `rust-jax` repository, therefore no graph-based Rust caller/impact claim is
  made. Text inspection found the new function's only current Rust callers in
  the focused test and macro forwarding path.
- The coordinator-supplied canonical working graph reports 285,534 nodes
  (285,399 active; 135 deactive) and 355,147 edges (355,033 active; 114
  deactive). A direct MCP lookup resolved the same name in a different store
  and returned an all-active graph sourced at `D:/work/projects/rust-jax`; that
  mismatched response was not used as completion evidence.

## Residual scope

The source `clean_up_dead_vars` helper and downstream consumers (`checkify`,
`program_order`, and Pallas interpreter paths) remain active and are not
claimed complete by this review. The Rust graph is current for the primary
checkout but stale for this worktree; no refresh or graph mutation was
performed.
