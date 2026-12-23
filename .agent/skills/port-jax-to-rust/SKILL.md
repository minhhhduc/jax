---
name: port-jax-to-rust
description: Use when translating upstream JAX Python modules, APIs, decorators, tests, examples, or tools into Rust in this repository.
---

# Port JAX to Rust

Translate a bounded component while preserving its behavior and recording the untranslated remainder.

Use Git commits and PR descriptions for translation handoffs, remaining work
and check results. Do not create a separate author contract, task report or
progress-document update for each slice. Update docs only when a lasting
requirement, architecture, API or semantic decision changes. Necessary graph
receipts stay in the existing analysis stores.

Read [requirements](../../../docs/requirements.md), then the relevant [source layout](../../../docs/architectures/source-layout.md), [API and macro](../../../docs/architectures/api-macros.md), and [graph workflow](../../../docs/architectures/migration-validation.md) sections.
Before translating any Python decorator or decorator factory, read the canonical [decorator-to-macro map](../../../docs/migration/decorator-macro-map.md). Look up the exact source-verified decorator entry before editing. Reuse an existing Rust macro when present; when no macro exists yet, implement the equivalent function-like/attribute form authorized by R-10/R-11 from the source/spec and update the map after review. Preserve the shared core, options, defaults, and order. Route questions to root/coordinator first; root resolves source/spec-defined technical details and escalates only a genuinely undecidable product or semantic choice to the user. Do not block on ordinary Rust syntax or a missing map entry when source behavior is clear.

## Establish the slice

- In an assigned linked worktree, pass its absolute path to every shell
  command and use absolute paths inside it for patches/file writes. Shell
  working directories do not retarget the patch tool. Verify containment
  before writing; report an accidental primary-checkout write immediately
  and let the coordinator recover it before source/index checks resume.

- Identify baseline source paths and symbols via `.degraph` and `.gitnexus/rust-jax` first, then read only the minimal needed slices of `.py`/`.rs` files (reading `.py` for reference is required; modifying `.py` files is forbidden). Confirm the connected store, repository, freshness, and coverage; never assume a partial graph is full coverage or that an absent edge proves irrelevance.
- Work in whole-module or subdirectory batches (~1,000–2,500 lines when practical), not micro-PRs or single-file churn.
- Preserve upstream-relative paths: `jax/_src/interpreters/batching.py` maps to `src/_src/interpreters/batching.rs`. Keep `/jax/` unchanged as reference source. Do not create a different hierarchy to simplify one task.
- Record required dependencies and missing behavior. Internal/experimental code, wrappers, tests, tools, and embedded/generated Python remain in final scope even when delivered incrementally.
- Use [depgraph navigation](../../../docs/architectures/depgraph-navigation.md) to identify the working graph (`jax-v0-12-1-full-working-20261211`, `DEPGRAPH_HOME=D:\work\projects\rust-jax\.degraph`), exact node IDs from `get_node_tree` (do not guess IDs in `get_node`), owned slice, and dependency frontier. Never run parallel `depgraph` calls and omit `expected_revision` when switching query types. `active` means translation/verification remains; `deactive` means the entire affected subtree is verified complete. Report evidence to the coordinator before any state change and preserve the baseline snapshot.

## Translate behavior and API forms

- If the handling of a source construct or dependency is unresolved, send root
  the exact source operation, available evidence, and concrete alternatives so
  root can ask the user before a solution is selected. The user explicitly
  includes imports such as NumPy: do not silently remove an import, choose a
  replacement library, or alter behavior. Keep dependent implementation pending
  and continue independent work. Established source-defined decisions and
  ordinary Rust syntax do not need to be reopened.
- Resolve import provenance explicitly: external `numpy` is a dependency;
  `jax.numpy` is JAX's own API and remains in the full translation scope.
  Do not conflate `np`/`jnp` aliases, host array behavior, or traced JAX
  operations. Do not port the external NumPy library or introduce a NumPy
  runtime dependency. Rust JAX must be independent of it, and `jax.numpy`
  remains fully required. Investigate the behavior of individual NumPy usages
  in JAX; ask the user if their handling remains unresolved.
- The `mesh_utils.py` host-array boundary is already approved in R-21: reuse
  Rust `ndarray` and add only a thin DeviceGrid/provider compatibility layer.
  Read [host device grids](../../../docs/architectures/host-device-grids.md).
  Do not reopen that dependency choice or write a new reshape/view/stride
  engine. Preserve device identity, source aliases/copies, errors, and operation
  order; `jax.numpy` and native numerical execution remain separate scope.
- Preserve validation, shapes, dtypes, promotion, effects, errors, and transformation composition. Do not substitute eager calculations for tracing or AD semantics merely to produce a working example.
- **Minimalism (ponytail style)**: Write the shortest working code with zero bloat or speculative abstractions to keep diffs and token usage minimal.
- **Strict priority order for non-JAX-specific internals** (especially numerical kernels and parallelism): (1) reuse an existing crate/helper in `Cargo.toml` (`faer`, `ndarray`, `ndarray-einsum`, `nalgebra`, `rustfft`, `so-special`, `sprs`, `statrs`, `num-bigint`, `num-complex`) > (2) use a proven Rust library > (3) hand-write code ONLY as a last resort. Keep JAX's outer module/function structure and signatures as thin wrappers delegating inside.
- **Frontend/contract scope (no GPU/TPU hardware emulation)**: Translate only the Python frontend/contract layer passed to native boundaries (validation, parameter types/order/defaults, IR/descriptor/params, exact source error classes/messages). Do NOT rewrite native GPU/TPU/Triton/XLA/TF kernels. Keep native algorithms in their existing implementation and consult [integrate-jax-native](../integrate-jax-native/SKILL.md) at native boundaries. Initial real backend target (Q-04) is Linux/WSL2 CPU (`pjrt_c_api_cpu_plugin.so`, optionally with `XLA_FLAGS=--xla_force_host_platform_device_count=4`); skip WSL2 e2e while `Wsl/E_ACCESSDENIED` blocks it, and keep `jax2tf.py` active if it requires TF.
- Provide function and function-like macro forms, plus attribute macros for decorator usage, through one shared implementation. Preserve options/defaults, expression evaluation count/order, macro hygiene, and stacked transformation order.
- For every decorator-bearing source file, record the map lookup in the worker report. Verify that function, function-like macro, and attribute forms reuse the same core, preserve options/defaults and evaluation count/order, and preserve Python stacked-decorator application order. A planned or named macro does not count as support.
- Compile-time macro expansion does not automatically move tracing, caching, or backend compilation to Rust compile time. Explain unresolved tracing or closure representation before making an architectural choice.

## Verify and hand off

Before reporting completion, verify each owned source method's defaults,
identity/aliasing, validation and error order, exact error class/message, and
delegated calls against its Rust implementation and behavior tests. A source
delegation is not implemented by returning an intermediate value or aliasing
another method. Use observable overriding providers and failure paths to test
that the required delegation actually occurs. Do not encode an implementation's
current behavior as an expected result without checking the pinned source.

Finish ALL files in a whole module or subdirectory (~1,000–2,500 lines when practical) before running ONE verification and integration cycle (no micro-PRs, no mid-module loops):
1. Run `cargo test --offline --test <t1> --test <t2>` covering all test binaries for the batch (do not run filtered single-function test loops).
2. Verify `Rs -> native` against recorded Python-free golden expectations/fixtures matching `Py -> native`, without executing Python. Skip WSL2 e2e while `Wsl/E_ACCESSDENIED` blocks it.
3. Land one branch/PR/merge into `work/jax-0.12.1-port`.
4. Run sequential `file:jax/jax/...` deactivation on `jax-v0-12-1-full-working-20261211`, then one `depgraph info jax-v0-12-1-full-working-20261211`.

Run `cargo clean` when `target/` exceeds 8–10 GiB. Refresh `.gitnexus/rust-jax` via `.agent\skills\review-rust-jax\scripts\analyze-rust.ps1` every few large batches. Compare invocation forms and compile-check valid/invalid macro syntax within the batch's test binaries.

Report mapped paths/symbols, implemented behavior, untranslated parts, actual check results, and blockers. Documentation examples express design intent, not proof that an API compiles. Do not introduce Python bridges or treat unavailable graph edges as evidence that code is unnecessary.
