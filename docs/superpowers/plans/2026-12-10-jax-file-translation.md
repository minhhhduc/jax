# File-scoped JAX 0.12.1 Translation Plan

> For agentic workers: use the project-local porting/review skills and subagent-driven development. This plan starts the translation queue; it does not reduce the final scope.

**Goal:** Translate all baseline Python to Rust, with every full-scope depgraph working node verified deactive and a current Rust-only GitNexus review before project completion.

**Architecture:** Preserve upstream-relative module paths. Workers receive one owned source file and dependency contracts rather than full repository context. The coordinator owns crate integration, graph state, coverage, and review.

**Tech stack:** Rust edition 2024, Cargo, existing native C/C++ unchanged, project-local depgraph/GitNexus. No Python execution in the Rust toolchain.

**Spec:** docs/requirements.md and docs/architectures/depgraph-navigation.md.

## Global constraints

- Baseline tag jax-v0.12.1, commit f89b64d60e936e8612f15d8d5dd0c0003d5007fb.
- Worker model: GPT-5.6 Luna, reasoning high, fresh context.
- All Python, tests, tools, and embedded/generated code remain in final scope.
- active means untranslated or unverified; deactive means translated and verified for the entire affected owned subtree.
- Never use the existing 7-file interpreter graph as proof of whole-project completion.
- Preserve baseline graphs; mutate only working copies after review and checks.
- No Python bridge, stub, TODO, blanket deactivate, ignored failure, or absent graph edge may count as completed translation.
- Graph checks supplement compiler/tests; all-deactive plus a GitNexus result alone is insufficient if source inventory is incomplete or executable checks fail.
- Do not read unrelated files by default. Retrieve exact dependency signatures/caller contracts from graphs when needed; file boundaries do not erase dependencies.

## Initial tasks

### Task 1: Full inventory and graph coverage

Owner: inventory_luna. Files: docs/migration/source-inventory.json and source-inventory.md; new .degraph reference artifacts.

- [ ] Inventory tracked .py/.pyi/notebooks and embedded/generated-code gaps; map source to Rust paths.
- [ ] Complete existing full scan, preserving the interpreter snapshot.
- [ ] Report actual covered files, unparsed/excluded files, and live session if still running.

### Task 2: Frozen dictionary

Owner: frozen_dict_luna. Files: src/_src/frozen_dict.rs and tests/frozen_dict_test.rs only.

- [ ] Read upstream jax/_src/frozen_dict.py; write tests before implementation.
- [ ] Translate copied immutable mapping, insertion-order iteration, indexing, equality, length, and order-independent hashing.
- [ ] Add constructor macro and document unavoidable Rust-specific formatting/type differences.
- [ ] Verify duplicate-key replacement, independence from source mutation, equality/hash across insertion orders, missing keys, and empty mappings.

### Task 3: Monitoring

Owner: monitoring_luna. Files: src/_src/monitoring.rs, src/monitoring.rs, and tests/monitoring_test.rs only.

- [ ] Read upstream monitoring module/tests and define typed callback/metadata contracts.
- [ ] Translate all listener categories, registration, recording, snapshots of getter lists, unregistration, and exact clear behavior.
- [ ] Provide equivalent function-like macros using the same core.
- [ ] Test callback order, duplicates, missing callbacks, metadata, reentrant registration/unregistration, getters returning independent lists, and clear behavior. Capture baseline quirks rather than silently fixing them.

### Task 4: Coordinator integration and review

Files: Cargo.toml, src/lib.rs, src/_src/mod.rs, progress ledger, graph/MCP data, docs.

- [ ] Integrate completed owned files and run formatting, Clippy, tests, and macro compile checks.
- [ ] Review source equivalence and accepted/remaining gaps.
- [ ] Create a separate Rust GitNexus index excluding /jax/ and analysis/build artifacts; verify file coverage and structural checks.
- [ ] Deactivate only verified corresponding working subtrees; retain unsupported behavior active.
- [ ] Dispatch the next independent file batch from the inventory; do not claim the initial batch completes JAX.

## Review focus

- Python dynamic/container semantics must not be replaced with silently different Rust behavior.
- Monitoring callbacks must not deadlock on reentrant calls or inherit an accidental snapshot policy.
- Macro arguments are evaluated once and preserve ordering.
- Any native-linked behavior remains unverified until exercised through a Python-free path.
- A partial graph or filtered Rust index cannot satisfy the final completion gate.
