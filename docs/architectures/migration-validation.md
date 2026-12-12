[Index](README.md) | [Requirements](../requirements.md)

# Graphs support migration and validation

| Scope | Tools | Purpose |
| --- | --- | --- |
| Upstream JAX in the `/jax/` clone | Previously parsed GitNexus and depgraph graphs | Understand the original implementation, dependencies, callers/callees, flows, and tests to translate into Rust. |
| This repository's Rust code, outside `/jax/` | GitNexus | Inspect Rust implementation structure and relationships, assess change impact, and trace execution flows. |

## Translating a Python component into Rust

1. Identify the baseline source path and symbol. Query the upstream GitNexus index with repository `jax` explicitly selected.
2. Use the canonical full-scope reference and working depgraph graphs documented in [depgraph navigation](depgraph-navigation.md). Verify the pinned checkout, parser failures, and opaque coverage gates before relying on individual dependencies; full inventory coverage does not imply every construct parsed successfully. Older interpreter-only graphs are historical and are not the current translation authority.
3. Follow callers, callees, and related tests to identify the complete translation scope. Map them to Rust paths using the repository's path rules.
4. Once implemented, use the Rust GitNexus index to compare corresponding call paths. Identify paths through functions, macros, and FFI so structural differences between the language graphs are not mistaken for missing logic.
5. Verify with Rust builds and tests. Graphs support inspection but do not prove behavioral equivalence or numerical correctness.

Use [depgraph state and navigation](depgraph-navigation.md) to track the selected slice and resume work through persisted states: `active` means remaining/unverified and `deactive` means translated and verified. Native propagation applies to owned subtrees and crossing edges. The coordinator verifies file-scoped subagent output before changing working states.

## A separate GitNexus index for Rust

- Analyze this repository, excluding `/jax/` even while the clone exists locally. Do not accidentally exclude this repository's `/jaxlib/` or `/jax_plugins/` implementations.
- Include relevant Rust library code, macros, bindings/adapters, tests, benchmarks, examples, and tools. Check scanner configuration so default filters do not omit those areas.
- Do not analyze index/graph data or build artifacts under `/.gitnexus/`, `/.degraph/`, or `target/` as source code.
- Use a separate repository/index name, provisionally `rust-jax`, and a separate storage slot within `/.gitnexus/`, provisionally `/.gitnexus/rust-jax/`. Preserve the existing upstream index sourced from `/jax/`; do not reuse its storage slot for Rust.
- Explicitly identify the upstream or Rust repository, commit/revision, and index freshness when querying. Refresh the index after relevant changes before relying on inspection results.
- Verify that the Rust index's file list contains no `jax/` prefix. Compare it with the intended `.rs` file inventory to detect omissions.
- Translation has started; consult [progress](../migration/progress.md) for actual Rust files, checks, and Rust index status. Do not infer Rust index availability from the existence of upstream graphs.
