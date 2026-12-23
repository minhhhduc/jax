---
name: review-rust-jax
description: Use when reviewing Rust JAX changes, checking translation coverage, tracing Rust callers, or assessing change impact with GitNexus and upstream graphs.
---

# Review Rust JAX

Read [requirements](../../../docs/requirements.md), [graph workflow](../../../docs/architectures/migration-validation.md), and [evidence limitations](../../../docs/architectures/evidence.md). Review the requested change and connected code; an upstream graph is not a Rust implementation graph.

## Bind the correct data

1. Discover available MCP tools and indexed repositories. Confirm both the source checkout and storage path, then select the repository explicitly on every scoped query. Check commit/revision, freshness, and file coverage.
2. Upstream GitNexus uses repo `jax`, sourced from `/jax/`, with local storage in root `/.gitnexus/`. For depgraph, select the active snapshot and store recorded in `docs/migration/graph-recovery.md` and `.degraph/canonical-store-location-verification-20261211.json`, not an older graph from a different release. The verified JAX 0.12.1 full-scope reference/working graphs are `jax-v0-12-1-full-reference-20261211` and `jax-v0-12-1-full-working-20261211` in the project-local `.degraph` store; the connected MCP store is separate. Recheck source, revision, parser/opaque gates, and coverage rather than assuming they remain current.
3. A connected MCP server may use a different registry/store and show unrelated repos or `GRAPH_NOT_FOUND`. A local registry file alone does not prove the server can access it. Inspect available local connection helpers and their environment before use; configure a project-local session or report the mismatch. Do not change global configuration or re-index into the upstream slot to fix a connection problem.
4. For Rust, use a separate repo/index and storage slot inside `/.gitnexus/`, provisionally `rust-jax` and `/.gitnexus/rust-jax/`. Exclude `/jax/`, analysis data, and generated build artifacts. Retain project `/jaxlib/` and `/jax_plugins/`, and verify coverage of intended Rust tests, macros, benchmarks, examples, and tools despite scanner defaults.

## Safe Rust index refresh

Use the repository-local wrapper for every Rust refresh:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File `
  .agent/skills/review-rust-jax/scripts/analyze-rust.ps1
```

`analyze-rust.ps1` resolves the workspace from its own script path and sets
process-local `GITNEXUS_HOME=<workspace>/.gitnexus` plus
`GITNEXUS_STORAGE_PATH=<workspace>/.gitnexus/rust-jax`. It invokes the
installed GitNexus CLI with `--skip-git --name rust-jax --index-only
--skip-fts --skip-skills --skip-agents-md --workers 2 --force`; do not replace
this with an unscoped `gitnexus analyze` command or leave
`GITNEXUS_STORAGE_PATH` inherited. The wrapper restores the caller's prior
environment in `finally`.

The wrapper fails closed if the resolved source is `/jax/`, the Rust slot is
the upstream root slot, the pinned upstream metadata is not present, the
native CLI exits nonzero, Rust metadata/registry aliases are wrong, or the
upstream root `meta.json`/`lbug` hashes change. A successful run writes
`.gitnexus/rust-jax/analyze-rust-guard.last.json`; inspect its native exit code,
storage paths, Rust metadata, and before/after upstream hashes. This receipt
proves storage isolation for that run only; it does not prove that no later
source edits made the graph stale.

After the wrapper, query the local MCP with `repo: "rust-jax"` explicitly and
verify source coverage, no `jax/`-prefixed Rust files, and clean cycles. Query
the upstream `jax` repository separately with its root storage path. Keep the
two receipts and their revisions distinct.

## Inspect the change

- Follow callers/callees and execution paths in the Rust index. Use upstream GitNexus/depgraph separately to compare translated behavior, path mappings, missing dependencies, and tests.
- If the Rust index is absent/stale, state what source inspection establishes and what graph evidence remains unavailable. Create/refresh it when needed for the task, preserving the upstream index. Do not invent a Rust index before Rust code exists.
- Interpret graph boundaries, truncation, missing FTS, macro expansion, dynamic dispatch, and FFI gaps explicitly. An absent edge does not establish dead code, completeness, or safety.
- Check [depgraph state semantics](../../../docs/architectures/depgraph-navigation.md) when reviewing progress or focus claims. Inspect owned descendants and crossing edges; neither deactive flags nor aggregate parent status independently prove Rust completeness. Keep baseline evidence distinct from mutable working graphs.
- Inspect shared function/macro behavior, evaluation and composition order, shape/dtype/effect rules, and Python-free native/build/test paths. Review unsafe boundaries using [native integration](../integrate-jax-native/SKILL.md).
- Run focused available Rust checks that exercise changed behavior. Graph counts and mock success do not prove runtime equivalence, numerical correctness, ABI compatibility, or hardware support.

## Review output

Report findings and checks in a concise agent handoff or PR review. Do not
create a review document for each task or repeat findings in progress docs.
Review each change once; after fixes, check the affected behavior and relevant
regressions instead of restarting the entire review. Existing machine receipts
remain the verification record; permanent documentation is for lasting design
or semantic decisions.

Lead with actionable findings, including severity, file/line, triggering case, consequence, and suggested fix. Then state repositories/commits and graph coverage used, actual check results, and residual gaps. With no findings, say so without implying unperformed checks passed. Do not modify code during a review unless requested.
