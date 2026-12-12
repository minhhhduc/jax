# Full-scope JAX-to-Rust execution queue

Generated: 2026-12-10T00:00:00Z (UTC) by `docs/migration/tools/build-work-queue.mjs`.
Baseline: JAX 0.12.1, tag `jax-v0.12.1`, commit `f89b64d60e936e8612f15d8d5dd0c0003d5007fb`, checkout `jax/`.

This is the deterministic dispatch queue derived from [source-inventory.json](source-inventory.json). It is an execution aid, not a completion claim: the inventory's active/deactive state is authoritative for scoped graph evidence, while migration status and full-graph reconciliation remain separate.

## Exact coverage

- Inventory references: **1281**; canonical source-qualified tasks: **1278**; duplicate references linked to an existing canonical task: **3**.
- Source files: **1132** (1129 active, 3 deactive).
- Notebooks: **41** (41 active, 0 deactive).
- Embedded Python-fence records: **101** (101 active, 0 deactive).
- Generated/template records: **7** (7 active, 0 deactive).
- Target collision groups requiring explicit merge/same-artifact contracts: **11**.
- Source-layout mapping validation: **valid for all entries**; no mapping is silently corrected.
- Inventory state: **1275 active**, **3 deactive**; connected depgraph file refs: **1132**; authoritative graph snapshot is `jax` (279857 nodes, 478850 edges, revision `d32387024b86...`).

Every inventory entry is present in `inventory_entries`; each points to a canonical task. Exact duplicate inventory references (currently generated candidates overlapping source files) share a canonical task. Distinct source files that map to one Rust target remain distinct tasks and are listed in `target_collisions` so a coordinator must define the merge/module contract.

## Workstreams

Canonical task counts are below. Embedded/generated entries are classified by inventory kind even when their source path also has a semantic source-file task.

| Workstream | Canonical tasks |
| --- | ---: |
| foundations | 245 |
| config/types/trees | 11 |
| native/bindings | 62 |
| tracing/transforms | 37 |
| lowering/cache | 10 |
| numerical subnamespaces | 173 |
| sharding/distributed | 21 |
| experimental/export/interop | 156 |
| plugins/jaxlib | 67 |
| tests/bench/examples | 354 |
| buildCItools | 37 |
| embedded/generated | 105 |

## Dispatch contract

1. The coordinator selects a bounded canonical task and supplies its per-file contract (symbols, dependency evidence, graph query scope, expected checks, and allowed ownership). The prompt stored on each task is a reusable handoff template, not a substitute for that contract. For decorator-bearing tasks, consult the canonical [decorator/macro map](decorator-macro-map.md) first.
2. Dispatch to GPT-5.6 Luna with high reasoning. The worker reads the requirements, relevant architecture documents, and applicable project skill; inspects the exact upstream source/callers/tests; edits only its owned Rust files and focused checks; and records untranslated behavior.
3. Treat connected depgraph node references as the sole graph authority; `inventory_state` is coverage evidence and `migration_status` is dispatch bookkeeping, not graph state. A scoped `verified` task does not deactivate the full graph. Do not infer dependency order: each task has `dependency_status: unresolved` and an empty dependency list until backed by a real source/graph query.
4. Review source parity, Rust behavior, native boundaries, path mapping, and Python-free checks. Update status only with evidence; retain blockers and unresolved behavior explicitly.

## Status meanings

- **queued**: Known task with a supplied contract, not yet started.
- **needs-contract**: Inventory task is not dispatch-ready because the coordinator has not supplied its per-file contract.
- **in-progress**: Bounded implementation is underway; evidence is incomplete.
- **review**: Implementation exists and awaits focused source/graph/test review.
- **verified**: Scoped evidence is recorded for this task; this does not imply full-graph reconciliation.
- **blocked**: A concrete blocker prevents progress; retain the blocker and required evidence.
- **inventory_state active/deactive** is coverage evidence from source-inventory; **depgraph_refs** point at connected graph authority. Neither is replaced by a queue status.

## Graph and completion boundary

The connected authoritative graph snapshot is `jax` from `D:/work/projects/rust-jax/jax` (279857 nodes, 478850 edges; all observed active). The inventory's older requested-graph record (`jax-v0-12-1-full`, status `failed-recovery-assigned`) is retained as inventory evidence only. The queue therefore records no invented dependency edges and never claims the project complete. R-18 remains the completion gate: all inventory coverage, all full-scope working-graph nodes deactive, current Rust-only GitNexus review, and passing Rust builds/tests are required.

See [work-queue.json](work-queue.json) for every entry, canonical task, target collision, scoped evidence, and per-task handoff prompt.
