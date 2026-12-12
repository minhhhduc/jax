# Open MPI cluster independent review

Review date: 2026-12-11

Scope: pinned JAX 0.12.1
(`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`) source
`jax/jax/_src/clusters/ompi_cluster.py`, compared with
`src/_src/clusters/ompi_cluster.rs`, the shared cluster protocol and registry,
the reused Slurm integer parser, and `tests/ompi_cluster_test.rs`.
This is a bounded provider/seam review, not a whole distributed-initializer or
native MPI completion claim.

## Finding

### P2 - Open MPI 5 delegation changes an empty override before the provider sees it

`OmpiCluster::get_coordinator_address` passes
`override_coordinator_port.filter(|port| !port.is_empty())` to the injected
`Mpi4pyProvider` (`src/_src/clusters/ompi_cluster.rs:55-59`). The pinned source
forwards `override_coordinator_port` unchanged to `Mpi4pyCluster`
(`jax/jax/_src/clusters/ompi_cluster.py:69-74`). Source truthiness is applied
inside the selected provider (`jax/jax/_src/clusters/mpi4py_cluster.py:52-56`),
not by `OmpiCluster`.

Repro: with the required Open MPI 5 environment keys and a spy provider,
`OmpiCluster::get_coordinator_address(&context, Some(BigInt::from(9)),
Some(""))` currently records `None`; the source-equivalent call records
`Some("")`. A provider that distinguishes an explicitly supplied empty port
from an absent option therefore gets different input (and can return a
different address or error). The existing `FakeMpi4py` test masks this by
calling `unwrap_or("4321")`, so its empty-override assertion does not inspect
the delegation contract.

Suggested fix: pass `override_coordinator_port` unchanged in the MPI 5 branch;
leave empty-string fallback to the injected provider, as in the source. Add a
spy assertion for `Some("")` and the timeout value. This does not require
inventing a native MPI implementation.

## Source-equivalent behavior verified

- `_is_ompi_5` checks all three process environment keys before examining the
  version. The Rust fallback for a missing/unparseable version uses ORTE
  presence exactly as source does. The shared `parse_integer_value` accepts the
  Python decimal grammar used here, including surrounding Unicode whitespace,
  ASCII signs, underscore placement, Unicode `Nd` digits, and arbitrary-size
  values.
- Legacy ORTE port derivation uses `BigInt`, adjusts truncating division to
  Python floor division, and normalizes the remainder to Python's Euclidean
  `%`. This preserves negative and very large job IDs. An empty override is
  correctly treated as false in the legacy branch.
- `launcher_ip` preserves the source regex's leftmost alternative search,
  nonempty `.+?` capture (including a first delimiter being consumed),
  newline-excluding dot behavior, and raw IPv6 capture without brackets. The
  focused edge tests exercise these cases.
- Open MPI 5 process-count, process-ID, and local-process-ID getters delegate
  through the injected provider. Coordinator timeout and nonempty override are
  passed through, and provider errors are propagated. Missing provider returns
  the source RuntimeError text. The legacy ORTE provider accepts and ignores
  the coordinator timeout just as source does. The empty-override
  normalization above is the only delegation mismatch found.
- `ClusterRegistry` retains source registration order:
  `ompi`, `slurm`, `mpi4py`, `tpu`, `gcetpu`, `gketpu`, and the inherited empty
  K8s name. The default registry's MPI4Py/other unsupported entries are
  explicit frontiers; they do not fabricate a fake MPI implementation. A real
  native MPI provider remains an active integration boundary.
- The Rust environment seam returns `Option<String>` and maps a missing value
  to `ClusterError::MissingEnvironment`; no `SharedMissingEnvironment` adapter
  exists in the current checkout. This is the project's explicit Rust error
  model rather than evidence of an additional OMPI mismatch with Python's
  `KeyError`.

## Verification

On Windows, in the current checkout:

- `cargo test --test ompi_cluster_test --test slurm_cluster_test --test cluster_test`:
  **23 passed**, 0 failed (7 OMPI, 9 Slurm, 7 cluster).
- `cargo fmt --all -- --check`: **passed**.
- `cargo clippy --all-targets -- -D warnings`: **passed**.

The local GitNexus MCP helper was queried explicitly for repositories `jax` and
`rust-jax`. It reports upstream `jax` at the pinned commit (1,816 files,
65,337 nodes, 170,934 edges) and a separate `rust-jax` slot (61 files, 1,062
nodes, 2,296 edges; staleness unknown). The Rust index did not contain an
`OmpiCluster` symbol, so it is not evidence for Rust caller coverage; direct
source inspection is used for that comparison. The helper's local depgraph
store does not expose the requested dated full-reference graph, while the
connected canonical depgraph receipt for
`jax-v0-12-1-full-reference-20261211` is revision
`1b023c38462339b73882e2563159e44a09e4212176c07bad04a3925a7fbb9e00`, sourced
from `D:/work/projects/rust-jax`, with 285,534 nodes and 355,147 edges (all
active). No source, test, Cargo, graph, or index state was changed by this
review.

## Residual scope

The native MPI/mpi4py-equivalent provider and the translated distributed
initializer consumer remain active frontiers. This review neither requires a
fake provider nor treats focused injected-provider tests as proof of real MPI
ABI or hardware behavior.
