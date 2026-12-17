# Translator dispatch prompt

Instantiate every field before dispatch. Select model `gpt-5.6-luna`, reasoning `high`, and a fresh context. A prompt template is not a dispatched task.

```text
Workspace: D:/work/projects/rust-jax
Task ID: {{canonical_queue_id}}
Baseline: JAX 0.12.1, f89b64d60e936e8612f15d8d5dd0c0003d5007fb
Model: GPT-5.6 Luna; reasoning: high
Task mode: {{contract-discovery | implementation | finding-fix}}

Read AGENTS.md, docs/requirements.md, the relevant architecture documents,
.agent/skills/port-jax-to-rust/SKILL.md and rust-best-practices/SKILL.md.
Read integrate-jax-native when this task crosses native/unsafe boundaries.
Read `docs/migration/decorator-macro-map.md` before translating any Python
decorator or decorator factory. Look up the exact source-verified entry first;
reuse an existing Rust macro and shared implementation when present; when no
macro exists yet, implement the equivalent form authorized by R-10/R-11 from
the source/spec and update the map after review. Verify options/defaults,
expression evaluation count/order, hygiene, and stacked transformation order.
Route questions to root/coordinator first. Root resolves source/spec-defined
technical details; only a genuinely undecidable product or semantic choice is
escalated to the user. Ordinary Rust syntax or a missing map entry is not a
blocker when source behavior is clear.

OWN ONLY:
{{exact_target_and_test_paths}}
You are not alone in this codebase. Preserve other workers' edits. Do not
edit Cargo manifests, module/export wiring, another owner's files, or graph
states. Request coordinator integration with exact changes when necessary.

WORKTREE ISOLATION:
Assigned worktree: {{absolute_worktree_path}}
Pass this exact workdir to every shell command. Use literal absolute
file-write paths rooted inside it. Do not use apply_patch in linked worktrees;
a shell command's workdir does not retarget that tool's workspace root. Verify the resolved target stays inside the assigned
worktree before each write; never format or patch the primary checkout.
If a write escapes the worktree, stop and report the exact paths to root.
Do not conceal it with an unreviewed restore while root checks are running.

SOURCE AND COVERAGE:
{{exact_upstream_paths_and_symbols}}
{{source_to_target_mapping_and_stub_or_generated_merges}}
{{upstream_graph_name_node_ids_and_source_revision}}
{{specific_remaining_source_behavior}}

CONTRACT:
Use {{inline_interface_contract_or_existing_lasting_document}}.
Do not create per-task author contracts, review reports or checkpoints.
Record handoffs and checks in commits and PRs; put machine receipts only in
the existing .degraph/.gitnexus stores.
Consumes: {{exact_provider_paths_signatures_and_readiness}}
Produces: {{exact_export_names_signatures_ownership_errors_and_types}}
Function/macro/decorator forms: {{concrete_invocations_and_shared_core}}
When a function and attribute retain a source-facing path such as
`jax::jit(f)`/`#[jax::jit]`, place the equivalent bang macro under the
Rust-only facade (`jax::macros::jit!(f)` or the upstream-relative internal
path `jax::macros::_src::<module>::<name>!`). Do not attempt same-name bang
and attribute re-exports; the verified namespace contract records the actual
compiler diagnostics and accepted alternatives.
Required behavior and assertions: {{named_tests_and_expected_values}}
Known gaps that must remain active: {{explicit_gaps_or_none}}

Use upstream GitNexus repo jax and the selected depgraph reference for
targeted definitions, callers, callees and related tests. Confirm actual
source/store/coverage. Use Rust repo rust-jax only for Rust; preserve both
indexes. Existing local MCP helpers may be used with explicit repo names.
Do not infer correctness from absent edges, counts, or unavailable FTS.

If any behavior, representation, provider, ABI, ownership, or error handling
is genuinely not determinable from the source/spec, do not guess. Block only
the dependent portion and report the exact source path and symbol, concrete
options and tradeoffs to root/coordinator. Root resolves source/spec-defined
technical details and escalates only a genuinely undecidable product or
semantic choice to the user; resume when root/coordinator resolves it. Ordinary
Rust syntax and an absent prior map entry are not genuine ambiguity; implement
the source-defined equivalent.

Implement the source behavior at matching Rust paths. Keep native C/C++
algorithms unchanged and connect directly through the agreed native API.
Do not execute upstream Python, introduce a Python runtime/build/test bridge,
invent a native ABI, or replace tracing/AD/JIT with successful placeholders.
If a provider contract is missing, report the precise symbol/behavior and
continue only independent work; do not silently fabricate shared types.

Write meaningful source-derived regression tests. Verify macro argument
order/count, borrowed inputs, defaults/errors and transformation composition
where applicable. Run {{focused_commands}}. Confirm expected failures before
the fix when practical, then passes; do not add tests that mirror a stub.

RETURN:
- Exact changed files, mapped source symbols and implemented behavior.
- Commands, exit codes, test counts and reviewable evidence.
- Every unimplemented behavior, representation difference and blocked provider.
- Exact coordinator wiring required and candidate working-node IDs.
- Never mark graph states yourself or declare the whole project complete.
```
