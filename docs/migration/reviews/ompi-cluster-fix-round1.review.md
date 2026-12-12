# Open MPI cluster fix round 1 review

Review date: 2026-12-11

Scope: the fix in `src/_src/clusters/ompi_cluster.rs` and its focused
`tests/ompi_cluster_test.rs` coverage, compared with pinned JAX 0.12.1
(`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`) and
`docs/migration/reviews/ompi-cluster-fix-round1.author.md`. The original
`ompi-cluster.review.md` and author reports are preserved. This is a bounded
seam re-review, not a native MPI or distributed-initializer completion claim.

## Verdict: ADDRESSED

The prior P2 is fixed. The MPI 5 branch now passes
`override_coordinator_port` unchanged to `Mpi4pyProvider`
(`src/_src/clusters/ompi_cluster.rs:55-57`). This matches pinned JAX, where
`OmpiCluster.get_coordinator_address` forwards the argument unchanged and the
selected MPI4Py provider applies its own truthiness fallback
(`jax/jax/_src/clusters/ompi_cluster.py:69-74`,
`jax/jax/_src/clusters/mpi4py_cluster.py:52-56`). The legacy ORTE branch still
handles an empty override as false and derives its source-compatible port.

The updated `FakeMpi4py` applies that truthiness rule inside the fake provider,
so its behavior no longer hides the delegation contract. `SpyMpi4py` records
`None`, `Some("")`, and a nonempty override, along with positive and negative
arbitrary-precision timeouts. The error spy returns and the tests assert the
provider error for coordinator, process-count, process-ID, and local-process-ID
getters, confirming `?` propagation on every MPI 5 path.

No new source mismatch was found. Discovery fallback, shared Unicode decimal
integer parsing, BigInt floor-division/Euclidean-remainder port derivation,
huge job IDs, leftmost/nonempty/newline regex behavior, raw IPv6 output,
source registry order, and missing-provider RuntimeError behavior remain as
reported in the original review.

## Verification

On Windows, in the current checkout:

- `cargo test --test ompi_cluster_test --test slurm_cluster_test --test cluster_test`:
  **25 passed**, 0 failed (9 OMPI, 9 Slurm, 7 registry/cluster).
- Owned formatting gate, `rustfmt --edition 2024 --check
  src/_src/clusters/ompi_cluster.rs tests/ompi_cluster_test.rs`: **passed**.
- `cargo fmt --all -- --check`: **passed** in this run.
- `cargo clippy --all-targets -- -D warnings`: **blocked by an unrelated
  `clippy::collapsible-if` diagnostic in `src/_src/dtypes.rs:1350`; no OMPI
  diagnostic or allowance was introduced.**

The connected canonical depgraph is
`jax-v0-12-1-full-reference-20261211` (revision
`1b023c38462339b73882e2563159e44a09e4212176c07bad04a3925a7fbb9e00`, source
`D:/work/projects/rust-jax`, 285,534 nodes and 355,147 edges, all active).
The local helper/store has a path/registry mismatch for that dated graph, as
tracked by the coordinator; no graph state or index was changed here. The
separate local GitNexus Rust slot remains stale for this newly translated
symbol, so graph evidence is used for source provenance only and direct source
inspection supplies the behavior comparison.

## Residual scope

The native MPI/mpi4py-equivalent provider and distributed initializer remain
active frontiers. This seam is an injected native-provider boundary and does
not fabricate an MPI implementation. This module has no Python decorator or
transformation API; function-like/attribute macro parity remains an active
project-wide requirement and is not claimed by this provider review.

No production source, tests, Cargo configuration, graph state, or index was
modified by this review; this file is the only review output.
