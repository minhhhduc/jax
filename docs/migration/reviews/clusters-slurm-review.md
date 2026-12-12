# Clusters and Slurm independent review

Review date: 2026-12-10

Scope: `jax/jax/_src/clusters/cluster.py`,
`jax/jax/_src/clusters/slurm_cluster.py`, and
`jax/jax/_src/clusters/__init__.py`, compared with
`src/_src/clusters/cluster.rs`, `src/_src/clusters/slurm_cluster.rs`, and
`src/_src/clusters/mod.rs`, their Rust tests, and the cluster migration
contract. This is a bounded translation review, not a whole-project
completion claim.

## Findings

### P1 - The registry is not connected to a translated distributed initializer

The source initializer calls `ClusterEnv.auto_detect_unset_distributed_params`
when any distributed parameter is unset (`jax/jax/_src/distributed.py:116-127`).
The Rust checkout has no translated `distributed` consumer and direct source
search finds no caller of `default_cluster_registry` or
`auto_detect_unset_distributed_params`; the only uses are the cluster module
definition and focused tests (`src/_src/clusters/cluster.rs:145-243`,
`tests/cluster_test.rs:78-193`). `default_cluster_registry` is only a factory
(`src/_src/clusters/cluster.rs:246-257`), while `ClusterRegistry::new()` starts
empty (`:111-131`).

Trigger: a Rust distributed initialization path has unset coordinator,
process-count, process-id, or local-device parameters. There is currently no
runtime path that invokes the source-equivalent detection, so the 12 isolated
registry/Slurm tests cannot demonstrate end-to-end auto-bootstrap.

Impact: default cluster discovery is not reachable from the translated runtime.
This is an integration gap, not a reason to fabricate Cloud TPU or other
provider implementations.

Suggested fix: wire the translated distributed initializer to create/use the
source-ordered default registry and pass a `SystemClusterContext` (or an
injected context for tests) through the detection call. Preserve the existing
unset-only filling, `JAX_COORDINATOR_PORT` read, timeout, and explicit
`cluster_detection_method` behavior at that boundary.

### P2 - Default provider identifiers conflate import-order labels with source provider names

The source classes use these `name` values: Slurm `"slurm"`, GCE TPU
`"gcetpu"`, and GKE TPU `"gketpu"` (`jax/jax/_src/clusters/slurm_cluster.py:27-30`,
`jax/jax/_src/clusters/cloud_tpu_cluster.py:177-180,219-222`). Kubernetes
inherits the base empty name (`jax/jax/_src/clusters/k8s_cluster.py:64-68`),
despite being imported as `K8sCluster` in `__init__.py`. The Rust default
registry instead registers `"gke_tpu"`, `"gce_tpu"`, and `"k8s"` as provider
names (`src/_src/clusters/cluster.rs:15-17,249-256`).

Trigger: explicit selection with a source provider name such as
`cluster_detection_method="gketpu"` or `"gcetpu"`. The source resolves that
class and then reports its actual environment status; the Rust registry reports
the name as unsupported because it only contains the underscore aliases.
Once those frontiers are implemented, the mismatch will still prevent source
compatible explicit selection. The current tests assert the alias list only
(`tests/cluster_test.rs:78-88`), so they do not expose the distinction.

Impact: explicit-provider lookup and its source error/log path diverge, and the
ordered registry cannot simultaneously serve as a source-name registry and an
import-module inventory.

Suggested fix: keep a separate import-order key from the provider's source
`name`, or provide an explicit alias map that resolves both while returning the
source name in diagnostics. Add source-derived tests for `gketpu`, `gcetpu`,
and the inherited K8s name rather than treating the inventory labels as proof
of provider-name parity. Keep these entries explicitly unavailable until their
providers are translated; do not replace them with false detection or fake
success.

### P2 - Debug diagnostics use provider keys instead of source class names

The source emits the class name for successful initialization
(`env.__name__`, `jax/jax/_src/clusters/cluster.py:71-75`) and class names in
the known-environments list (`:88-90`). Rust emits `provider.name()` for both
messages (`src/_src/clusters/cluster.rs:188-206`). For Slurm this changes the
observable message from `Initializing distributed JAX environment via
SlurmCluster` to `... via slurm`; the no-provider message likewise lists
provider keys rather than Python class names.

Trigger: enable the shared logger's debug output and run default Slurm
detection, or run detection with no present provider.

Impact: canonical logger routing is correct, but downstream diagnostics and
source-compatible log assertions see different message text. This can make
provider selection harder to diagnose and is externally visible once the
shared logging sink is configured.

Suggested fix: carry a source display/class name separately from the provider
selection key (for example `SlurmCluster`, `OmpiCluster`, `Mpi4pyCluster`,
`GkeTpuCluster`, `GceTpuCluster`, and `K8sCluster`) and use it only in these
messages. Preserve the canonical logger name
`jax._src.clusters.cluster`; no alternate logger or fake provider is needed.

### P2 - Slurm integer parsing is narrower than Python `int()`

The source delegates every Slurm integer to Python `int()`
(`jax/jax/_src/clusters/slurm_cluster.py:37-42,60-70`). Python accepts valid
underscore-separated decimal strings such as `"1_000"` (and decimal Unicode
digits), while Rust strips one sign and calls `BigInt::parse_bytes`
(`src/_src/clusters/slurm_cluster.rs:113-132`), which rejects those forms.

Trigger: an environment provider supplies `SLURM_PROCID=1_000` or another
Python-valid non-ASCII decimal representation. Source returns the integer;
Rust returns `ClusterError::InvalidInteger`.

Impact: otherwise valid source-compatible Slurm environments fail before
distributed initialization. The current plus-sign, negative, huge-value, and
malformed-value tests do not cover this lexical difference.

Suggested fix: use a parser with Python base-10 lexical behavior (including
valid underscore placement and decimal digits), or document and test an
intentional narrowing before claiming source-equivalent parsing. Retain
`BigInt`; the arbitrary-precision and Python non-negative modulo behavior are
already correct.

## Source-equivalent behavior verified

- `ClusterRegistry` preserves the six source import positions and keeps
  unsupported provider families explicit. The unsupported entries are not
  treated as implemented providers or successful detection.
- Explicit selection preserves the source quirk: a found provider that reports
  `is_env_present == false` is logged and retained for getter calls
  (`src/_src/clusters/cluster.rs:155-180`; source
  `jax/jax/_src/clusters/cluster.py:54-65`). Unknown selections leave all
  supplied values unchanged.
- Detection fills only `None` parameters (`src/_src/clusters/cluster.rs:208-235`)
  and reads the coordinator-port override from the supplied context. It does
  not mutate process-global environment variables. Zero-valued `BigInt`
  parameters remain supplied values rather than being mistaken for `None`;
  an empty/`None` Slurm port override computes the source port, while a
  nonempty value (including `"0"`) is passed through.
- `CloudTpuStatus::Unknown` is not treated as `Absent`; local device IDs stay
  unset until a provider supplies an explicit non-TPU status. This is the
  correct partial boundary for the untranslated Cloud TPU provider, not a
  fabricated negative detection result.
- Slurm presence checks exactly the five source keys, including empty-but-
  present values (`slurm_cluster.rs:20-30`). Coordinator parsing covers plain
  hosts, comma lists, padded ranges, and mixed comma/range lists; the override
  port is passed through unchanged. BigInt process/local-rank values preserve
  negative and arbitrarily large inputs, and negative job IDs use Python's
  non-negative modulo (`slurm_cluster.rs:37-50`). The Slurm timeout parameter
  is accepted and ignored just as in the source provider.
- Missing and malformed environment values return explicit Rust errors. The
  Rust provider protocol's associated methods are the appropriate mapping for
  Python classmethods here; this source has no decorator, attribute-macro, or
  transformation API, so no bang/attribute macro mapping is applicable. The
  `__init__.py` to `mod.rs` namespace mapping is present.
- The shared logger path is canonical in Rust (`jax._src.clusters.cluster` at
  `cluster.rs:299-305`); only the class-name message text remains divergent as
  described above.

## Remaining integration and provider frontiers

Cloud TPU, MPI/OpenMPI, Kubernetes, GKE, and GCE implementations remain
explicitly untranslated. Their `Unknown`/unavailable status is an honest
partial boundary and must not be counted as source completeness or replaced
with invented `false`/success behavior. The default distributed initializer
integration is a separate required consumer even though the generic provider
protocol and injected-context tests are sound.

The focused tests are implementation-shaped and green; they do not cover the
source provider-name map, source debug class names, Python underscore/Unicode
integer forms, prefilled-parameter preservation in every combination, or a
real distributed initializer caller.

## Verification

On Windows, with no source or graph writes made during this review:

- `cargo test --test cluster_test --test slurm_cluster_test`: **12 passed**
  (5 cluster and 7 Slurm).
- `cargo test --all-targets`: **135 passed**, 0 failed.
- `cargo clippy --all-targets -- -D warnings`: **passed**.
- `cargo fmt --all -- --check`: **passed**.

The pinned upstream checkout is JAX 0.12.1 at commit
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`. The local recovery manifest
records the clusters partition (`jax-v0-12-1-partition-src-clusters-20261210`)
as 7 Python files, 332 nodes, and 441 edges. The upstream GitNexus metadata
is at `.gitnexus` for `/jax/` (1,816 files; the pinned commit), and the
separate Rust receipt is `.gitnexus/rust-jax/analyze-rust-guard.last.json`
(61 files, 1,062 nodes, 2,296 edges, indexed 2026-12-10T13:16:01Z, empty
`lastCommit` because this checkout has no Git commit). The Rust index contains
no `/jax/` files and its storage path is separate from the upstream slot.

The connected GitNexus MCP registry did not expose repositories named `jax` or
`rust-jax` during this review, so no live symbol/impact query was used. Graph
claims above come only from the existing local receipts; source comparison and
caller absence were established by direct read-only inspection. No index,
graph state, source, test, Cargo, or other report files were modified.
