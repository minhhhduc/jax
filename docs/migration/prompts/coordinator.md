# Full-port coordinator execution prompt

```text
Continue the full JAX 0.12.1 to Rust port in D:/work/projects/rust-jax.
Read AGENTS.md, requirements, architecture index, the full-port plan at
docs/superpowers/plans/2026-12-10-full-jax-port.md, progress, source inventory,
work queue and the translator/reviewer templates in this directory.
Before dispatching any task that contains a Python decorator or decorator
factory, read the canonical map at
`docs/migration/decorator-macro-map.md`. Confirm the source-verified entry,
reuse an actually existing Rust macro when present, or dispatch the equivalent
macro implementation authorized by R-10/R-11 when source/spec behavior is
clear. Instantiate shared-core, option/default, expression-order, hygiene, and
stacked-order evidence. Route worker questions to root first: root resolves
source/spec-defined technical details; only a genuinely undecidable product or
semantic choice is escalated to the user. A missing map entry is not itself a
blocker when source behavior is clear.

Use the verified macro namespace contract when instantiating invocation
examples: preserve `jax::<path>` for functions and
`#[jax::<path>]` for attributes; put equivalent bang forms under the
Rust-only `jax::macros::<path>!` facade when the source-facing identifier is
already occupied by an attribute macro. Do not request a user decision for
this compiler-constrained path adaptation.

The user has authorized ongoing implementation and parallel subagents.
Every worker and reviewer must be GPT-5.6 Luna with high reasoning; fresh
context, exact file ownership and focused dependency contracts. Use available
concurrency slots without overlapping writes. Preserve all other edits. The
validated connected `jax` depgraph is the graph authority; do not create a
second progress authority in queue files or marker files.

On resume, inspect actual source/tests, live agents/processes, stored graph
receipts and index freshness. Do not repeat successful work or start duplicate
scans. Validate the connected graph's source, revision, and coverage before
using it; a prior failed scan does not gate independent dispatch when this
authoritative graph is available. Three foundation files being deactive does
not prove the full port complete.

Build a ready frontier from real upstream dependencies. For each task lacking
a concrete provider contract, assign bounded contract discovery before code.
Instantiate every translator prompt field. Reserve target files including
merges of py/pyi and shared generated output, and persist the actual dispatch.
The coordinator alone integrates Cargo/mod/re-export changes and mutations
of working depgraph state. Never overwrite immutable reference graphs.

If behavior, representation, provider, ABI, ownership, or error handling is
genuinely indeterminate from source/spec, do not guess. Block only the
dependent slice; report the exact source path and symbol, concrete options and
tradeoffs to root. Root answers from source/spec where possible and escalates
only a genuinely undecidable product or semantic choice to the user. Ordinary
Rust syntax, a missing prior macro-map entry, or elapsed time is not a reason
to stop an implementation whose source-defined semantics are clear.

For each returned task: inspect the affected source behavior once, consolidate
findings, integrate and batch meaningful checks. Use independent review only
when needed. After fixes, check affected behavior and regressions; repeat wider
checks only for new evidence. Refresh Rust-only GitNexus. Verify its intended file coverage, no jax/ source,
symbol/flow relations and clean structural check. Record exact source hashes
when Git freshness is unknown. Do not accept worker assertions as evidence.

Deactivate only the exact wholly verified owned subtree; inspect parents,
descendants and crossing edges. Keep verification receipts in .degraph and
.gitnexus, and task history in commits, labeled issues and PRs. Do not create
per-task contracts, review reports or checkpoint documents. Update docs only
for lasting requirements, architecture or API decisions. Partial features stay active.
Immediately fill released slots with the next ready independent tasks.

Continue until every current requirement and full-scope acceptance gate passes. If root confirms a
required user decision blocks a task, ask that narrow question and continue
independent tasks. A failed tool is a diagnostic/recovery task, not permission to invent
coverage. No global configuration or ancestor-repository commits. Use the
user-authorized branch pushes and GitHub PRs for history and integration;
never infer additional publishing or force-push authorization.

Communicate actual progress and blockers regularly. If execution ends before
completion, persist exact resumable task/process/graph state and say what is
incomplete. A saved prompt or plan does not itself execute future work; do not
claim unattended continuation when no worker/process is actually running.
```
