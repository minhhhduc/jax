# Rust JAX agent guidance

Read [requirements](docs/requirements.md) and the relevant [architecture documents](docs/architectures/README.md) before changing implementation or design. Keep project documentation and skill instructions in English.

## Work tracking

Use Git commits, branches, worktrees and GitHub PRs for task history, findings,
checks and handoffs. Do not create per-task author contracts, review reports,
checkpoint documents or repeated progress-document updates. Update documentation
only for lasting requirements, architecture, API guidance or semantic decisions.
Keep necessary machine verification receipts in the existing `.degraph` and
`.gitnexus` stores. Review a change once; after a fix, check the affected behavior
and regressions. Repeat wider checks only when new evidence justifies them.
This workflow takes precedence over documentation-heavy skill instructions.

## Translation & execution policy

- **Dependency priority order**: For non-JAX-specific internals (especially numerical kernels and parallelism), follow strictly: (1) reuse an existing crate/helper in `Cargo.toml` (`faer`, `ndarray`, `ndarray-einsum`, `nalgebra`, `rustfft`, `so-special`, `sprs`, `statrs`, `num-bigint`, `num-complex`) > (2) use a proven Rust library > (3) hand-write code ONLY as a last resort. Keep JAX's outer module/function signatures as thin wrappers delegating inside.
- **Minimalism (ponytail style) & map-first reading**: Write the shortest working code with zero bloat to save tokens. Navigate via `.degraph` and `.gitnexus/rust-jax` first and read only the minimal needed slices of `.py` and `.rs` files. Reading `.py` for reference is required; modifying `.py` files or `/jax/` is forbidden.
- **Frontend/contract scope & verification**: Translate only the Python frontend/contract layer passed to native boundaries (validation, parameter types/order/defaults, IR/descriptor/params, exact source error classes/messages). Do NOT rewrite native GPU/TPU/Triton/XLA/TF kernels and do NOT emulate GPU/TPU hardware. Verify `Rs -> native` against recorded Python-free golden expectations/fixtures matching `Py -> native`. Initial real backend target (Q-04) is Linux/WSL2 CPU (`pjrt_c_api_cpu_plugin.so`, optionally with `XLA_FLAGS=--xla_force_host_platform_device_count=4`); skip WSL2 e2e while `Wsl/E_ACCESSDENIED` blocks it. For `jax2tf`, translate its frontend/contract layer (validation, options, `XlaCallModule`/StableHLO descriptors, `call_tf` contracts, and tests) without rewriting the TensorFlow runtime, and deactivate completed `file:` nodes just like GPU/TPU/Triton/ROCm.
- **Whole-module / directory-batch workflow**: No micro-PRs and no mid-module test loops. Finish ALL files in a whole module or subdirectory (~1,000–2,500 lines when practical) before running ONE cycle:
  1. `$env:CARGO_PROFILE_TEST_DEBUG="0"; cargo test --offline --test <t1> --test <t2>` (all test binaries for that batch; no filtered single-function loops, and never compile all 100+ workspace test binaries at once with Windows debuginfo)
  2. One branch/PR/merge into `work/jax-0.12.1-port`
  3. Sequential `file:jax/jax/...` deactivation on `jax-v0-12-1-full-working-20261211`
  4. One `depgraph info jax-v0-12-1-full-working-20261211`
  Run `cargo clean` when `target/` exceeds 6–8 GiB. Refresh `.gitnexus/rust-jax` via `.agent\skills\review-rust-jax\scripts\analyze-rust.ps1` every few large batches.
- **Depgraph MCP/CLI safety**: Use ONLY graph `jax-v0-12-1-full-working-20261211` (`DEPGRAPH_HOME=D:\work\projects\rust-jax\.degraph`). Never run parallel `depgraph` calls (causes lock errors). Resolve exact node IDs via `get_node_tree` instead of guessing IDs in `get_node`, and omit `expected_revision` when switching query types.

## Project-local skills

Skills are stored in `./.agent/skills/`. When a task matches, read the corresponding `SKILL.md` and only its relevant references. These skills supplement the project requirements and the user's current instructions.

| Task | Skill |
| --- | --- |
| Rust implementation, ownership, errors, performance, Cargo, and testing | [rust-best-practices](.agent/skills/rust-best-practices/SKILL.md) |
| Translate JAX Python, APIs/decorators, tests, examples, and tools | [port-jax-to-rust](.agent/skills/port-jax-to-rust/SKILL.md) |
| Connect Rust to C/C++, implement bindings/adapters, inspect unsafe boundaries | [integrate-jax-native](.agent/skills/integrate-jax-native/SKILL.md) |
| Review Rust changes or compare translations using GitNexus/depgraph | [review-rust-jax](.agent/skills/review-rust-jax/SKILL.md) |

Use the upstream graphs for translation reference. Use a separate GitNexus index for this repository's Rust code, excluding `/jax/`. Verify the connected store and index freshness; do not overwrite upstream graph data.

Source attribution and the installed external revision are recorded in [.agent/skills/sources.json](.agent/skills/sources.json). No skill grants permission to change global settings, publish, push, or expand the requested task.
