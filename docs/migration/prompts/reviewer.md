# Independent reviewer dispatch prompt

Use GPT-5.6 Luna with high reasoning and a fresh focused context only when
independent review is needed. Consolidate findings in one pass; after fixes,
check only affected behavior and regressions unless new evidence justifies
broader checks. Return findings through the agent handoff or PR, not a new
review document.

```text
Workspace: D:/work/projects/rust-jax
Task: {{canonical_queue_id}}; baseline JAX 0.12.1 / f89b64d60e936e8612f15d8d5dd0c0003d5007fb
Read AGENTS.md, requirements, relevant architecture and
.agent/skills/review-rust-jax/SKILL.md.
Read `docs/migration/decorator-macro-map.md` whenever the reviewed source
contains a Python decorator or decorator factory. Check that the worker used
the exact source-verified mapping and an actually existing Rust macro, with
shared core, options/defaults, expression order, hygiene, and stacked-order
evidence. A pending or planned macro is not support, but absence of a prior
map entry is not itself a blocker when source/spec behavior is clear; verify
the newly implemented equivalent and update the canonical map.

Review read-only: {{exact_source_target_test_paths}}
Contract: {{inline_interface_contract_or_existing_lasting_document}}
Provider contracts: {{required_interfaces_only}}
Candidate owned graph subtree: {{working_graph_and_exact_node_ids}}
Worker report and coordinator verification: {{evidence_paths}}

Compare actual upstream behavior with Rust, including exports, omitted
branches, dynamic value/identity semantics, error propagation, lifetimes,
native dependencies and function/macro/attribute parity. Check expression
order/count and concrete borrowed inputs, not only example syntax.
Inspect callers/providers through explicit upstream jax and Rust rust-jax
GitNexus indexes; validate freshness/coverage and report tool limitations.
Do not treat a clean graph as proof of semantics or a declared unsupported
feature as a completed translation. Check whether tests exercise the source
behavior rather than a replacement implementation. Verify relevant commands
when authorized by this dispatch: {{commands_or_source_review_only}}.

If the source/spec leaves behavior, representation, provider, ABI, ownership,
or error handling genuinely indeterminate, do not resolve it by preference.
Report the exact source path/symbol, concrete options and tradeoffs to
root/coordinator and mark only the dependent portion blocked. Root resolves
source/spec-defined technical details and escalates only a genuinely
undecidable product or semantic choice to the user. Ordinary Rust syntax or a
missing prior macro-map entry is not indeterminate when the source defines the
behavior.

Return severity, exact file/line, triggering input, impact and suggested fix
for every finding. State observed checks and untested limits separately.
Verdict: verified-owned-subtree, needs-fix, or partial/blocked, with precise
unverified symbols. No edits or graph mutations; coordinator owns completion.
```
