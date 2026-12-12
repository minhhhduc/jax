# Open MPI cluster author report

Scope: `jax/jax/_src/clusters/ompi_cluster.py` translated to
`src/_src/clusters/ompi_cluster.rs`, with source-order registry wiring and
shared Python-style integer parsing in the cluster modules.

Implemented behavior:

- ORTE/Open MPI `<5` detection and coordinator derivation preserve arbitrary
  precision, Python floor division/modulo for negative job IDs, empty override
  fallback, and source leftmost `tcp`/`tcp6` URI matching (including raw IPv6
  capture and newline behavior).
- Process and local-rank getters use the injected `ClusterContext`; no process
  environment mutation is performed.
- Open MPI `5+` delegates only through an injected `Mpi4pyProvider`. Without a
  provider, getters return the source RuntimeError text. No Python bridge,
  fake MPI success, or invented native ABI is supplied.
- The default registry now registers `OmpiCluster` in the original first
  position. Slurm reuses the shared arbitrary-precision Unicode decimal parser.

Tests in `tests/ompi_cluster_test.rs` cover huge/negative/Unicode integers,
override behavior, IPv4/IPv6 and regex edge cases, missing/invalid URI errors,
MPI5 absence and injected delegation, and registry integration.

Verification:

- `cargo test --test ompi_cluster_test --test slurm_cluster_test --test cluster_test` — 23 passed.
- `cargo clippy --all-targets -- -D warnings` — passed.
- `cargo fmt --all` — passed.

Untranslated frontier: a real native MPI4Py-equivalent implementation remains
an external provider integration. The Rust seam is ready, but no dependency or
MPI ABI is fabricated in this task.

Graph evidence: the connected canonical depgraph
`jax-v0-12-1-full-reference-20261211` reported source
`D:/work/projects/rust-jax` and returned active node
`file:jax/jax/_src/clusters/ompi_cluster.py` (source lines 1-111, six
children). No graph state or index was changed.
