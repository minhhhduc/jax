# Cluster migration contract

Sources:

- jax/jax/_src/clusters/cluster.py
- jax/jax/_src/clusters/slurm_cluster.py
- jax/jax/_src/clusters/__init__.py

The Rust mapping is src/_src/clusters/cluster.rs,
src/_src/clusters/slurm_cluster.rs, and src/_src/clusters/mod.rs.

## Provider and registry contract

ClusterEnv is a Rust provider protocol. ClusterContext supplies environment
values and an explicit CloudTpuStatus; SystemClusterContext reads std::env but
leaves cloud-TPU status Unknown because the cloud_tpu_init provider is not
translated yet. Unknown is never silently treated as false or as successful
TPU detection.

ClusterRegistry preserves Python's class-registration order after the source
provider modules are imported: `ompi`, `slurm`, `mpi4py`, `tpu`, `gcetpu`,
`gketpu`, and the empty K8s name. The cloud TPU module defines
`BaseTpuCluster`, then `GceTpuCluster`, then `GkeTpuCluster`; its import alias
order does not change that registration order. Only Slurm is implemented in
this slice. Other names are explicit unavailable providers, not fabricated
implementations; their provider families remain active in the migration
inventory.

Provider selection keys and source diagnostic class names are separate. The
source names are `OmpiCluster`, `SlurmCluster`, `Mpi4pyCluster`,
`BaseTpuCluster`, `GceTpuCluster`, `GkeTpuCluster`, and `K8sCluster`; debug
messages use these class names while explicit selection uses the source
`name` values above.

Default detection skips opt-in providers and chooses the first present
non-opt-in provider. Explicit selection first resolves by name. If the
provider exists but reports is_env_present == false, the source error is
logged and the provider is still retained for getter calls, preserving the
source quirk. An unknown selected name logs an error and leaves all supplied
values unchanged.

Logging uses the canonical source logger name jax._src.clusters.cluster
through the shared logging registry. The translated registry is not yet
called by a translated `distributed.py` initializer; that consumer is a
separate active integration task, and this slice does not fabricate an
initializer or success path.

## Slurm contract

Slurm presence requires exactly SLURM_JOB_ID, SLURM_STEP_NODELIST,
SLURM_NTASKS, SLURM_PROCID, and SLURM_LOCALID to be present, regardless of
whether their values are empty. Integer getters preserve arbitrary precision
and negative values with num-bigint and match Python `int()` decimal syntax:
ASCII signs, surrounding Unicode whitespace, Unicode `Nd` decimal digits, and
single underscores only between digits. Invalid literals return the source
`invalid literal for int() with base 10: ...` text using the shared Python
representation helper. Unicode `Nd` blocks are normalized by their offset
modulo ten, which handles the five adjacent mathematical digit sets as well
as non-BMP scripts such as Adlam without a partial script table.

Without an override, the coordinator port is
int(SLURM_JOB_ID) % 2**12 + 61440, using Python's non-negative modulo
semantics even for negative job IDs. A non-empty JAX_COORDINATOR_PORT override
is passed through unchanged. First-host parsing preserves the source behavior
for plain hosts, comma lists, padded ranges, and mixed comma/range lists.

Tests use injected contexts and do not mutate process-global environment
variables. Cloud TPU providers, MPI/OpenMPI, Kubernetes, GKE, and GCE
providers remain explicit untranslated frontiers.

