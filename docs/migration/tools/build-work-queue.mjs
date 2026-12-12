#!/usr/bin/env node

/**
 * Build the full-scope JAX-to-Rust execution queue from source-inventory.json.
 *
 * The inventory is authoritative for coverage and active/deactive evidence.
 * This generator deliberately does not infer dependency order: no dependency
 * edges are present in the inventory, and the full reference graph is still
 * incomplete. Set WORK_QUEUE_GENERATED_AT for reproducible metadata.
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const scriptDir = path.dirname(fileURLToPath(import.meta.url));
const migrationDir = path.resolve(scriptDir, "..");
const repoRoot = path.resolve(migrationDir, "../..");
const inventoryPath = path.join(migrationDir, "source-inventory.json");
const queuePath = path.join(migrationDir, "work-queue.json");
const markdownPath = path.join(migrationDir, "work-queue.md");

const inventoryText = fs.readFileSync(inventoryPath, "utf8");
const inventory = JSON.parse(
  inventoryText.charCodeAt(0) === 0xfeff ? inventoryText.slice(1) : inventoryText,
);

const collections = [
  ["source_files", inventory.source_files ?? []],
  ["notebooks", inventory.notebooks ?? []],
  ["embedded_candidates", inventory.embedded_candidates ?? []],
  ["generated_candidates", inventory.generated_candidates ?? []],
];

const categoryNames = [
  "foundations",
  "config/types/trees",
  "native/bindings",
  "tracing/transforms",
  "lowering/cache",
  "numerical subnamespaces",
  "sharding/distributed",
  "experimental/export/interop",
  "plugins/jaxlib",
  "tests/bench/examples",
  "buildCItools",
  "embedded/generated",
];

// Read-only connected depgraph evidence captured before queue generation.
// This is a snapshot receipt, not a mutable progress state.
const connectedDepgraph = {
  graph: "jax",
  source: "D:/work/projects/rust-jax/jax",
  revision: "d32387024b864c148a0f9f0f949e966c8ee6321d3d9b0bbdcfe5895bc6c0da77",
  nodes: { total: 279857, active: 279857, deactive: 0 },
  edges: { total: 478850, active: 478850, deactive: 0 },
  evidence: "mcp__depgraph__get_graph_info(graph=\"jax\")",
};

function isEmbeddedKind(kind) {
  return kind === "embedded-python-fences" || kind === "generated-or-template";
}

function classify(upstream, kind) {
  const p = upstream.toLowerCase();
  if (isEmbeddedKind(kind)) return "embedded/generated";
  if (
    /(^|\/)(\.github|build|ci|tools)(\/|$)/.test(p) ||
    /(^|\/)(build_wheel|setup|conftest)\.py$/.test(p) ||
    /(^|\/)(scripts|build_tools)(\/|$)/.test(p)
  ) {
    return "buildCItools";
  }
  if (
    /(^|\/)(tests|benchmarks|examples)(\/|$)/.test(p) ||
    p === "conftest.py"
  ) {
    return "tests/bench/examples";
  }
  if (p.startsWith("jaxlib/") || /(^|\/)(plugins?)(\/|$)/.test(p)) {
    return "plugins/jaxlib";
  }
  if (
    p.startsWith("jax/experimental/") ||
    p.startsWith("jax/export/") ||
    p.includes("jax2tf") ||
    p.includes("interop") ||
    p.startsWith("jax/extend/")
  ) {
    return "experimental/export/interop";
  }
  if (
    /(^|\/)(sharding|distributed|multihost|mesh|pmap|shard_map)(\/|_|\.|$)/.test(p) ||
    p.includes("multi_process") ||
    p.includes("fault_tolerance")
  ) {
    return "sharding/distributed";
  }
  if (
    /(^|\/)(numpy|scipy|lax|random|nn|sparse)(\/|\.|$)/.test(p) ||
    /(^|\/)_src\/(numpy|scipy|lax|random|nn|sparse)(\/|\.|$)/.test(p)
  ) {
    return "numerical subnamespaces";
  }
  if (
    /(^|\/)(ffi|lib|xla_bridge|profiler|cuda|rocm|tpu)(\/|_|\.|$)/.test(p) ||
    p.includes("_ffi") ||
    p.includes("custom_call")
  ) {
    return "native/bindings";
  }
  if (
    /(^|\/)(interpreters|transforms|ad|batching|api_util|linear_util|core|jaxpr)(\/|_|\.|$)/.test(p) ||
    p.includes("autodiff") ||
    p.includes("tracing") ||
    p.includes("custom_derivative")
  ) {
    return "tracing/transforms";
  }
  if (
    /(^|\/)(compilation|compiler|cache|caches|lowering|mlir|stages)(\/|_|\.|$)/.test(p) ||
    p.includes("lower") ||
    p.includes("compile")
  ) {
    return "lowering/cache";
  }
  if (
    /(^|\/)(config|types|dtypes|tree|trees|pytree|shape)(\/|_|\.|$)/.test(p) ||
    p.includes("abstract_array") ||
    p.includes("weakref")
  ) {
    return "config/types/trees";
  }
  return "foundations";
}

function taskId(upstream) {
  return `task:${upstream}`;
}

function entryId(collection, upstream, rust) {
  return `inventory:${collection}:${upstream}|${rust}`;
}

function expectedTarget(ref) {
  const { collection, upstream, kind } = ref;
  if (collection === "notebooks") {
    const notebook = upstream.replace(/\.ipynb$/i, ".rs");
    return notebook.startsWith("jax/") ? `src/${notebook.slice(4)}` : notebook;
  }
  if (kind === "embedded-python-fences") return upstream;
  if (kind === "generated-or-template" && !/\.(py|pyi)$/i.test(upstream)) return upstream;

  let mapped = upstream;
  if (mapped === "jax/__init__.py") mapped = "src/lib.rs";
  else if (mapped.startsWith("jax/")) mapped = `src/${mapped.slice(4)}`;
  mapped = mapped.replace(/\.(py|pyi)$/i, ".rs");
  mapped = mapped.replace(/(^|\/)__init__\.rs$/i, "$1mod.rs");
  return mapped;
}

function promptFor(task) {
  const sourceList = task.source_upstreams.map((x) => `\`${x}\``).join(", ");
  return [
    "You are GPT-5.6 Luna (high reasoning) owning one bounded JAX-to-Rust queue task.",
    `Canonical task: ${task.id}. Baseline source: ${sourceList}. Rust target: \`${task.rust_targets.join("`, `")}\`.`,
    `Workstream: ${task.category}. Read docs/requirements.md, the relevant architecture documents, the applicable project skill, and docs/migration/decorator-macro-map.md before editing; the map lookup is mandatory whenever the source contains a decorator or decorator factory.`,
    "Preserve upstream-relative paths, API names, validation, shapes/dtypes, errors, tracing/transformation semantics, and native boundaries; do not add Python runtime or bridge code.",
    "Inspect the exact source, callers/callees, primitive rules, exports, and related tests. Dependency order is intentionally unresolved; do not invent ordering or mark unrelated tasks complete.",
    "The coordinator must attach the per-file contract before dispatch. If it is absent, report needs-contract and do not claim readiness. Implement only the owned source/target files and focused Rust checks.",
    "For decorator-bearing source, report the exact map entry, actual macro reuse or newly implemented equivalent, shared-core/options/defaults/evaluation-order/hygiene/stack-order evidence, and update the map after review. A pending mapping is not support until implemented, but a missing prior entry is not a blocker when source/spec behavior is clear; ask only genuine semantic questions. Report mapped symbols, behavior translated, untranslated remainder, dependency evidence, checks actually run, direct depgraph node evidence, and blockers. Do not mutate graph state or treat queue status as graph authority.",
  ].join(" ");
}

const refs = [];
for (const [collection, entries] of collections) {
  entries.forEach((entry, index) => {
    if (!entry.upstream || !entry.rust || !entry.kind || !entry.status) {
      throw new Error(`${collection}[${index}] is missing required inventory fields`);
    }
    refs.push({
      collection,
      index,
      upstream: entry.upstream,
      rust: entry.rust,
      kind: entry.kind,
      inventory_status: entry.status,
      source_entry: entry,
    });
  });
}

const taskMap = new Map();
for (const ref of refs) {
  const key = `${ref.upstream}|${ref.rust}`;
  if (!taskMap.has(key)) {
    const category = classify(ref.upstream, ref.kind);
    taskMap.set(key, {
      id: taskId(ref.upstream),
      source_upstreams: [ref.upstream],
      rust_targets: [ref.rust],
      category,
      inventory_refs: [],
      migration_status: ref.inventory_status === "deactive" ? "verified" : "needs-contract",
      inventory_state: ref.inventory_status,
      depgraph_refs: [],
      graph_evidence: [],
      verification_scope: ref.inventory_status === "deactive" ? "scoped inventory evidence; full-graph reconciliation pending" : "none",
      contract_status: "not-attached",
      dependency_status: "unresolved",
      dependencies: [],
      target_collision_group: null,
    });
  }
  const task = taskMap.get(key);
  task.inventory_refs.push(entryId(ref.collection, ref.upstream, ref.rust));
  if (!task.source_upstreams.includes(ref.upstream)) task.source_upstreams.push(ref.upstream);
  if (ref.inventory_status === "active") {
    task.inventory_state = "active";
    task.migration_status = "needs-contract";
    task.verification_scope = "none";
  }
  if (ref.source_entry.verification) task.graph_evidence.push(ref.source_entry.verification);
}

const tasks = [...taskMap.values()];
const targetMap = new Map();
for (const task of tasks) {
  for (const target of task.rust_targets) {
    if (!targetMap.has(target)) targetMap.set(target, []);
    targetMap.get(target).push(task);
  }
}

const targetCollisions = [];
for (const [target, targetTasks] of [...targetMap.entries()].sort(([a], [b]) => a.localeCompare(b))) {
  if (targetTasks.length < 2) continue;
  const group = `target:${target}`;
  const ids = targetTasks.map((task) => task.id).sort();
  for (const task of targetTasks) task.target_collision_group = group;
  targetCollisions.push({
    group,
    target,
    canonical_task_ids: ids,
    source_upstreams: ids.flatMap((id) => tasks.find((task) => task.id === id).source_upstreams).sort(),
    resolution: "Preserve each source-qualified task; coordinator must define the Rust merge/module or same-artifact contract before implementation.",
  });
}

for (const task of tasks) {
  task.source_upstreams.sort();
  task.rust_targets.sort();
  task.inventory_refs.sort();
  task.graph_evidence.sort((a, b) => JSON.stringify(a).localeCompare(JSON.stringify(b)));
  const sourceRefs = refs.filter((ref) => ref.collection === "source_files" && task.inventory_refs.includes(entryId(ref.collection, ref.upstream, ref.rust)));
  task.depgraph_refs = sourceRefs.map((ref) => ({
    graph: "jax",
    node_id: `file:${ref.upstream}`,
    status: "active",
    revision: connectedDepgraph.revision,
    authority: "connected depgraph baseline",
  }));
  task.prompt = promptFor(task);
}
tasks.sort((a, b) => a.id.localeCompare(b.id));

const inventoryEntries = refs.map((ref) => ({
  entry_id: entryId(ref.collection, ref.upstream, ref.rust),
  collection: ref.collection,
  index: ref.index,
  upstream: ref.upstream,
  rust_target: ref.rust,
  kind: ref.kind,
  category: classify(ref.upstream, ref.kind),
  inventory_status: ref.inventory_status,
  inventory_state: ref.inventory_status,
  canonical_task_id: taskId(ref.upstream),
  dependency_status: "unresolved",
  depgraph_ref: ref.collection === "source_files" ? {
    graph: "jax",
    node_id: `file:${ref.upstream}`,
    status: "active",
    revision: connectedDepgraph.revision,
    authority: "connected depgraph baseline",
  } : null,
}));

const mappingMismatches = refs
  .filter((ref) => expectedTarget(ref) !== ref.rust)
  .map((ref) => ({
    collection: ref.collection,
    upstream: ref.upstream,
    observed_rust_target: ref.rust,
    expected_rust_target: expectedTarget(ref),
    reason: "The observed target does not follow the pinned source-layout mapping rule; coordinator review is required before dispatch.",
  }));
const mappingCounts = Object.fromEntries(
  collections.map(([collection]) => {
    const entries = refs.filter((ref) => ref.collection === collection);
    return [collection, { checked: entries.length, mismatches: mappingMismatches.filter((x) => x.collection === collection).length }];
  }),
);

const statusCounts = Object.fromEntries(
  ["queued", "needs-contract", "in-progress", "review", "verified", "blocked"].map((status) => [
    status,
    tasks.filter((task) => task.migration_status === status).length,
  ]),
);
const categoryCounts = Object.fromEntries(
  categoryNames.map((category) => [category, tasks.filter((task) => task.category === category).length]),
);
const collectionCounts = Object.fromEntries(
  collections.map(([collection, entries]) => [
    collection,
    {
      references: entries.length,
      active: entries.filter((entry) => entry.status === "active").length,
      deactive: entries.filter((entry) => entry.status === "deactive").length,
    },
  ]),
);

const generatedAt = process.env.WORK_QUEUE_GENERATED_AT ?? new Date().toISOString();
const queue = {
  schema_version: 1,
  queue_kind: "jax-rust-full-scope-execution",
  generated_at_utc: generatedAt,
  generated_by: "docs/migration/tools/build-work-queue.mjs",
  baseline: {
    release: inventory.baseline.release,
    tag: inventory.baseline.tag,
    commit: inventory.baseline.commit,
    checkout: inventory.baseline.checkout,
    source_inventory: "docs/migration/source-inventory.json",
  },
  scope_policy: {
    objective: "Translate every baseline Python source, notebook Python, embedded Python fence, and generated/template candidate into Rust-compatible behavior without Python.",
    path_mapping: inventory.mapping_rules,
    decorator_macro_map: "docs/migration/decorator-macro-map.md",
    hierarchy_policy: "Mirror the complete upstream directory/module tree in Rust, including untranslated files as explicit markers. Preserve jax/ -> src/, root jax/__init__.py -> src/lib.rs, package __init__.py/.pyi -> mod.rs, and all other source directories without regrouping.",
    full_graph_reconciliation: "pending",
    dependency_policy: "unresolved unless directly evidenced by a real source/graph query; this queue contains no invented dependency order.",
    contract_policy: "Every dispatch requires a coordinator-supplied per-file contract. Queue prompts are bounded templates, not contracts.",
    completion_policy: "Never claim whole-project completion from this queue. Completion requires full inventory coverage, a current full-scope deactive working graph, Rust-only GitNexus review, and passing Rust checks per R-18.",
  },
  statuses: {
    queued: "Known task with a supplied contract, not yet started.",
    "needs-contract": "Inventory task is not dispatch-ready because the coordinator has not supplied its per-file contract.",
    "in-progress": "Bounded implementation is underway; evidence is incomplete.",
    review: "Implementation exists and awaits focused source/graph/test review.",
    verified: "Scoped evidence is recorded for this task; this does not imply full-graph reconciliation.",
    blocked: "A concrete blocker prevents progress; retain the blocker and required evidence.",
    inventory_state: {
      active: "Source-inventory state means translation or verification remains.",
      deactive: "Source-inventory state carries scoped evidence; preserve connected depgraph baseline state and full-graph reconciliation separately.",
    },
    depgraph_refs: "Direct connected depgraph node references are authoritative for graph state. Missing refs mean the inventory item is outside the parsed source graph (not complete).",
  },
  coverage: {
    inventory_references: refs.length,
    canonical_tasks: tasks.length,
    duplicate_inventory_references: refs.length - tasks.length,
    target_collision_groups: targetCollisions.length,
    collection_counts: collectionCounts,
    migration_status_counts: statusCounts,
    inventory_state_counts: {
      active: tasks.filter((task) => task.inventory_state === "active").length,
      deactive: tasks.filter((task) => task.inventory_state === "deactive").length,
    },
    depgraph_file_refs: tasks.reduce((count, task) => count + task.depgraph_refs.length, 0),
    category_counts: categoryCounts,
    represented_every_inventory_entry: inventoryEntries.length === refs.length,
  },
  source_inventory_counts: inventory.counts,
  graph_authority: connectedDepgraph,
  mapping_validation: {
    rule: "Expected targets are computed from the pinned source-layout rules; mismatches are not silently corrected.",
    counts: mappingCounts,
    mismatches: mappingMismatches,
    valid: mappingMismatches.length === 0,
  },
  inventory_graph_baseline: inventory.graph,
  target_collisions: targetCollisions,
  inventory_entries: inventoryEntries,
  canonical_tasks: tasks,
};

if (!queue.coverage.represented_every_inventory_entry || tasks.length !== taskMap.size) {
  throw new Error("Queue coverage validation failed");
}
if (new Set(inventoryEntries.map((entry) => entry.entry_id)).size !== inventoryEntries.length) {
  throw new Error("Inventory entry IDs are not unique");
}
if (new Set(tasks.map((task) => task.id)).size !== tasks.length) {
  throw new Error("Canonical task IDs are not unique");
}
if (tasks.some((task) => task.dependency_status !== "unresolved" || task.dependencies.length !== 0)) {
  throw new Error("Dependency policy violation: an unsupported dependency edge was introduced");
}

function markdown() {
  const c = queue.coverage;
  const lines = [
    "# Full-scope JAX-to-Rust execution queue",
    "",
    `Generated: ${queue.generated_at_utc} (UTC) by \`${queue.generated_by}\`.`,
    `Baseline: ${queue.baseline.release}, tag \`${queue.baseline.tag}\`, commit \`${queue.baseline.commit}\`, checkout \`${queue.baseline.checkout}\`.`,
    "",
    "This is the deterministic dispatch queue derived from [source-inventory.json](source-inventory.json). It is an execution aid, not a completion claim: the inventory's active/deactive state is authoritative for scoped graph evidence, while migration status and full-graph reconciliation remain separate.",
    "",
    "## Exact coverage",
    "",
    `- Inventory references: **${c.inventory_references}**; canonical source-qualified tasks: **${c.canonical_tasks}**; duplicate references linked to an existing canonical task: **${c.duplicate_inventory_references}**.`,
    `- Source files: **${c.collection_counts.source_files.references}** (${c.collection_counts.source_files.active} active, ${c.collection_counts.source_files.deactive} deactive).`,
    `- Notebooks: **${c.collection_counts.notebooks.references}** (${c.collection_counts.notebooks.active} active, ${c.collection_counts.notebooks.deactive} deactive).`,
    `- Embedded Python-fence records: **${c.collection_counts.embedded_candidates.references}** (${c.collection_counts.embedded_candidates.active} active, ${c.collection_counts.embedded_candidates.deactive} deactive).`,
    `- Generated/template records: **${c.collection_counts.generated_candidates.references}** (${c.collection_counts.generated_candidates.active} active, ${c.collection_counts.generated_candidates.deactive} deactive).`,
    `- Target collision groups requiring explicit merge/same-artifact contracts: **${c.target_collision_groups}**.`,
    `- Source-layout mapping validation: **${queue.mapping_validation.valid ? "valid for all entries" : `${queue.mapping_validation.mismatches.length} mismatches requiring review`}**; no mapping is silently corrected.`,
    `- Inventory state: **${c.inventory_state_counts.active} active**, **${c.inventory_state_counts.deactive} deactive**; connected depgraph file refs: **${c.depgraph_file_refs}**; authoritative graph snapshot is \`${queue.graph_authority.graph}\` (${queue.graph_authority.nodes.total} nodes, ${queue.graph_authority.edges.total} edges, revision \`${queue.graph_authority.revision.slice(0, 12)}...\`).`,
    "",
    "Every inventory entry is present in `inventory_entries`; each points to a canonical task. Exact duplicate inventory references (currently generated candidates overlapping source files) share a canonical task. Distinct source files that map to one Rust target remain distinct tasks and are listed in `target_collisions` so a coordinator must define the merge/module contract.",
    "",
    "## Workstreams",
    "",
    "Canonical task counts are below. Embedded/generated entries are classified by inventory kind even when their source path also has a semantic source-file task.",
    "",
    "| Workstream | Canonical tasks |",
    "| --- | ---: |",
    ...categoryNames.map((category) => `| ${category} | ${c.category_counts[category]} |`),
    "",
    "## Dispatch contract",
    "",
    "1. The coordinator selects a bounded canonical task and supplies its per-file contract (symbols, dependency evidence, graph query scope, expected checks, and allowed ownership). The prompt stored on each task is a reusable handoff template, not a substitute for that contract. For decorator-bearing tasks, consult the canonical [decorator/macro map](decorator-macro-map.md) first.",
    "2. Dispatch to GPT-5.6 Luna with high reasoning. The worker reads the requirements, relevant architecture documents, and applicable project skill; inspects the exact upstream source/callers/tests; edits only its owned Rust files and focused checks; and records untranslated behavior.",
    "3. Treat connected depgraph node references as the sole graph authority; `inventory_state` is coverage evidence and `migration_status` is dispatch bookkeeping, not graph state. A scoped `verified` task does not deactivate the full graph. Do not infer dependency order: each task has `dependency_status: unresolved` and an empty dependency list until backed by a real source/graph query.",
    "4. Review source parity, Rust behavior, native boundaries, path mapping, and Python-free checks. Update status only with evidence; retain blockers and unresolved behavior explicitly.",
    "",
    "## Status meanings",
    "",
    ...Object.entries(queue.statuses).filter(([key]) => key !== "inventory_state" && key !== "depgraph_refs").map(([key, value]) => `- **${key}**: ${value}`),
    `- **inventory_state active/deactive** is coverage evidence from source-inventory; **depgraph_refs** point at connected graph authority. Neither is replaced by a queue status.`,
    "",
    "## Graph and completion boundary",
    "",
    `The connected authoritative graph snapshot is \`${queue.graph_authority.graph}\` from \`${queue.graph_authority.source}\` (${queue.graph_authority.nodes.total} nodes, ${queue.graph_authority.edges.total} edges; all observed active). The inventory's older requested-graph record (\`${queue.inventory_graph_baseline.requested}\`, status \`${queue.inventory_graph_baseline.status}\`) is retained as inventory evidence only. The queue therefore records no invented dependency edges and never claims the project complete. R-18 remains the completion gate: all inventory coverage, all full-scope working-graph nodes deactive, current Rust-only GitNexus review, and passing Rust builds/tests are required.`,
    "",
    "See [work-queue.json](work-queue.json) for every entry, canonical task, target collision, scoped evidence, and per-task handoff prompt.",
    "",
  ];
  return lines.join("\n");
}

fs.mkdirSync(path.dirname(queuePath), { recursive: true });
fs.writeFileSync(queuePath, `${JSON.stringify(queue, null, 2)}\n`, "utf8");
fs.writeFileSync(markdownPath, markdown(), "utf8");
console.log(`Wrote ${path.relative(repoRoot, queuePath)} and ${path.relative(repoRoot, markdownPath)}`);
console.log(`Inventory references: ${refs.length}; canonical tasks: ${tasks.length}; target collisions: ${targetCollisions.length}`);
