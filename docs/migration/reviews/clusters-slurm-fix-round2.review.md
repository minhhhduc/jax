# Clusters and Slurm fix round 2 review

Review date: 2026-12-11

Scope: the round-2 Unicode decimal parser fix in
`src/_src/clusters/slurm_cluster.rs` and `tests/slurm_cluster_test.rs`, compared
with the pinned JAX `int()` contract and the Unicode 15.0 data used by the
project's `unicode-general-category = 0.6.0` dependency. Existing author and
review reports were preserved unchanged. This is a focused parser re-review,
not a distributed-initializer or whole-project review.

## Verdict: ADDRESSED

The remaining round-1 P2 is addressed. Reducing the offset modulo ten now
handles all five adjacent mathematical `Nd` sets in Unicode 15, while isolated
non-BMP blocks such as Adlam retain their ordinary zero-through-nine offsets.
No new parser failure was found in the requested fixtures.

The acknowledged missing translated distributed consumer remains an active
out-of-bounded-module integration frontier. This review does not require a
fake Rust initializer or claim global distributed bootstrap.

## Unicode 15 source evidence

The pinned crate table reports Unicode 15.0.0
(`unicode-general-category-0.6.0/src/lib.rs:20`) and records the mathematical
decimal range U+1D7CE-U+1D7FF as one contiguous `DecimalNumber` range
(`src/tables.rs:3789`). The round-2 implementation's
`(value - block_start) % 10` (`src/_src/clusters/slurm_cluster.rs:157-176`)
therefore maps each of the five ten-digit sets correctly. The same table gives
the non-BMP Adlam range U+1E950-U+1E959 as an isolated ten-digit range
(`src/tables.rs:4024`). Superscript U+00B2 is `OtherNumber`, not `Nd`
(`src/tables.rs:89`), so rejecting it is correct.

These are direct Unicode 15 category fixtures, not a Python runtime oracle.

## Requested edge cases verified

- U+1D7D8/U+1D7D9 (mathematical double-struck zero/one), U+1D7E2
  (sans-serif zero), and mixed underscores parse as decimal digits.
- The final nines from all five mathematical sets
  (U+1D7D7, U+1D7E1, U+1D7EB, U+1D7F5, U+1D7FF) parse to `99999`.
- Non-BMP Adlam U+1E950/U+1E959 with an underscore parses correctly.
- Superscript U+00B2 is rejected with the source-shaped invalid-literal text.
- The parser still enforces ASCII signs, surrounding Unicode whitespace, one
  underscore only between digits, arbitrary-precision BigInt conversion, and
  Python's non-negative modulo for negative Slurm job IDs.

## No new findings

The modulo change does not alter the valid isolated ten-digit blocks or the
invalid grammar cases. The existing provider-key/class-name fixes remain
source-correct, and unsupported Cloud TPU/OpenMPI/MPI4Py/K8s/GCE/GKE
providers remain explicit partial frontiers rather than fabricated detection.
`ClusterContext` injection and `SystemClusterContext`'s real environment read
remain the intended generic boundary. No source, Cargo, macro, or native
provider integration is implicated by this parser fix.

## Verification

On Windows:

- `cargo test --test cluster_test --test slurm_cluster_test --test effects_test`:
  **32 passed** (7 cluster, 9 Slurm, 16 effects).
- `cargo test --all-targets`: **141 passed**, 0 failed in the current checkout.
- `cargo clippy --all-targets -- -D warnings`: **passed**.
- `cargo fmt --all -- --check`: **passed**.
- `rustfmt --edition 2024 --check` passed for the owned cluster source and
  tests.

The pinned JAX source remains 0.12.1 at commit
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`. Existing GitNexus receipts remain
separate and unchanged: the Rust receipt is
`.gitnexus/rust-jax/analyze-rust-guard.last.json`, with storage separate from
the upstream `/jax/` slot and no `/jax/` source files in the Rust index. The
connected MCP registry still does not expose `jax` or `rust-jax`, so no live
graph query or refresh was used. No source, test, Cargo, index, graph, or
existing report file was modified; this new review file is the only output.
