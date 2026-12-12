# Clusters and Slurm fix round 1 review

Review date: 2026-12-11

Scope: the round-1 changes in `src/_src/clusters/cluster.rs`,
`src/_src/clusters/slurm_cluster.rs`, `tests/cluster_test.rs`, and
`tests/slurm_cluster_test.rs`, compared with the pinned source
`jax/jax/_src/clusters/cluster.py`, `slurm_cluster.py`, `__init__.py`, the
cloud TPU/K8s class definitions, and `docs/migration/contracts/clusters.md`.
This is a bounded fix re-review, not a distributed-initializer or whole-project
completion review.

## Finding

### P2 - The Unicode Nd mapper rejects valid supplementary-plane decimal blocks

`decimal_digit` scans backward from each `Nd` code point until the previous
code point is not `Nd`, then accepts only offsets below ten
(`src/_src/clusters/slurm_cluster.rs:157-176`). Unicode mathematical decimal
digits form several adjacent ten-digit blocks in the supplementary plane
(U+1D7CE-U+1D7FF). For example, U+1D7D8 (`𝟘`) is a valid Python decimal digit,
but its immediately preceding code point U+1D7D7 is also `Nd`; the scan reaches
U+1D7CE and computes offset 10, so the Rust parser rejects it. Python's
`int()` accepts these `Nd` digits, as required by the cluster contract.

Trigger: `SLURM_PROCID="𝟘𝟙"` (or any of the later adjacent mathematical
decimal blocks). Arabic-Indic and fullwidth digits pass the new test, but they
are isolated ten-code-point blocks and do not exercise this case.

Impact: valid source-compatible non-BMP Slurm integer values return
`ClusterError::InvalidInteger`, despite the contract's promise to accept
Unicode `Nd` decimal digits. The issue is lexical only; BigInt precision,
signs, whitespace, underscore placement, and negative modulo are unaffected.

Suggested fix: obtain each code point's actual Unicode decimal value from a
value-aware Unicode decimal table/API, or use a generated mapping keyed by
code point. Do not infer a ten-digit block by scanning contiguous `Nd` code
points. Add tests for at least U+1D7D8-U+1D7D9 and another later mathematical
digit block, plus an invalid non-`Nd` supplementary character.

## Prior finding disposition

The three prior P2 findings are resolved in the submitted scope:

- The default registry now follows source class-registration order, not the
  import alias spelling: `ompi`, `slurm`, `mpi4py`, `tpu`, `gcetpu`, `gketpu`,
  and K8s's inherited empty name (`src/_src/clusters/cluster.rs:15-19,260-287`).
  This order follows the actual class definitions: `BaseTpuCluster`, then
  `GceTpuCluster`, then `GkeTpuCluster` (`jax/jax/_src/clusters/cloud_tpu_cluster.py:78,177,219`),
  regardless of the `__init__.py` alias import order. Tests cover source keys,
  source class names, and explicit unavailable provider errors
  (`tests/cluster_test.rs:78-124`).
- Selection keys and source diagnostic names are now separate. Built-in
  providers report `source_class_name()` in debug messages while explicit
  selection still uses the source `name` (`cluster.rs:94-97,198-218`; Slurm
  override at `slurm_cluster.rs:71-78`). This restores `SlurmCluster` and the
  other source class names while retaining `slurm`, `gcetpu`, `gketpu`, and the
  empty K8s selection key.
- Slurm parsing now handles surrounding Unicode whitespace, ASCII `+`/`-`,
  Unicode `Nd` digits, valid single underscores between digits, arbitrary-size
  BigInts, and source-shaped invalid-literal display text
  (`slurm_cluster.rs:118-154`; `cluster.rs:65-88`). The tests cover Arabic-
  Indic and fullwidth digits, valid underscores, invalid underscore placement,
  and the shared Python representation helper.

The P1 missing translated distributed initializer remains acknowledged as the
next integration task. It is outside this bounded module fix: no fake consumer
or success stub is required here, and this review does not claim global
distributed bootstrap.

## Behavior checked without new findings

- Source class-registration behavior is the source of truth for registry order;
  `__init__.py` import aliases do not reorder classes already defined by the
  cloud TPU module.
- Explicit selection retains the source nonfunctional-provider quirk: log the
  error, retain the provider, then run getters for unset values. Unknown names
  preserve all supplied values. Provider families not translated here remain
  explicit unavailable frontiers, never fabricated false detection or success.
- `None` versus zero-valued parameters remains correct; detection fills only
  unset values. A nonempty coordinator-port override, including `"0"`, passes
  through, while `None`/empty computes the Slurm port. Negative job IDs use
  Python's non-negative modulo, and the Slurm timeout remains accepted and
  ignored as in the source.
- Slurm presence still requires exactly the five source keys, including empty
  present values. Host parsing preserves plain, comma-list, padded-range, and
  mixed range forms. Process count, process ID, and local-rank getters retain
  negative and arbitrarily large values without process-global environment
  writes.
- `ClusterContext` remains a valid generic injected provider boundary;
  `SystemClusterContext` reads the real process environment. `Unknown` Cloud
  TPU status is not coerced to `Absent`, and the cloud TPU/native provider
  frontiers remain explicit partial capabilities.
- `ClusterError::InvalidInteger` reuses the canonical Python representation
  helper for quote/control/Unicode formatting. The source classmethod maps to
  associated Rust methods; these source files have no decorator requiring a
  function-like or attribute macro mapping. The `__init__.py` to `mod.rs`
  namespace mapping remains correct.

## Verification

On Windows, with no source, test, Cargo, index, graph, or other report files
modified by this re-review:

- `cargo test --test cluster_test --test slurm_cluster_test`: **15 passed**
  (7 cluster and 8 Slurm).
- `cargo test --test effects_test`: **16 passed**; no effects files changed in
  this scope.
- `cargo test --all-targets`: **139 passed**, 0 failed in the current checkout.
- `cargo clippy --all-targets -- -D warnings`: **passed**.
- `cargo fmt --all -- --check`: **passed**.
- `rustfmt --edition 2024 --check` passed for the owned cluster source and
  tests.

The pinned upstream source remains JAX 0.12.1 at commit
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`. Existing local GitNexus receipts
remain separate: upstream metadata is in `.gitnexus`, while
`.gitnexus/rust-jax/analyze-rust-guard.last.json` records the Rust index at
61 files, 1,062 nodes, and a separate storage path, with no `/jax/` files. The
connected MCP registry did not expose `jax` or `rust-jax` during this review,
so no live graph query was used; source and call-site conclusions are from
direct read-only inspection and existing receipts. No index refresh or graph
state change was performed.
