# Bounded mesh topology completion gate

Source checkpoint: `8d7c8b0ec9e630e6a11e466aea2816e3c9058e30`.
Upstream: JAX 0.12.1, `f89b64d60e936e8612f15d8d5dd0c0003d5007fb`.

## Reviewed scope

The proposed transaction covers only six function subtrees in
`jax/jax/_src/mesh_utils.py`: `_tpu_v2_v3_create_device_mesh` (10 nodes),
`_v4i_v8i_create_device_mesh` (7), `_v5e_create_device_mesh` (22),
`_v5p_create_device_mesh` (14), `_get_physical_tpu_mesh` (20), and
`_7x_create_device_mesh` (11). Their union contains 84 nodes and 27 crossing
edges. Prior deactive IDs are frozen separately; expected post-state is
327 deactive nodes and 309 deactive edges under the endpoint rule.

DeviceGrid conversion, reshape inference, rank-zero errors and writable
overlapping/zero-stride views are repaired. ndarray provides indexing and
array operations; device identity, source phase order, views and gather copies
are preserved by the wrapper. Physical topology preserves NumPy integer dtype
discovery, fixed-width/object reduction, signed intp shape limits and deferred
metadata getters. The 7x path preserves late conversion of the original input.

Independent reviews:

- `mesh-grid-compat-final.review.md`: 42 focused tests and strict lint/format;
- `mesh-physical-topology-fix-round1.review.md`: 35 focused tests and strict
  lint/format at its earlier branch baseline;
- `mesh-v5-handlers-fix-round1.review.md`: source capture/key/phase corrections
  as recorded in the integrated v5 review artifacts.

The authoritative combined run passes 559 tests across 63 summaries, workspace
Clippy and formatting, with all 145 source hashes unchanged. The isolated Rust
index covers all 130 Rust files, 425 indexed files and 8,160 nodes, with zero
cycles or excluded-path leaks. Twenty-three contexts resolve exactly; incoming
GenericEffect calls remain a documented lower bound across nine Effect
implementations. These structural results do not establish a fully expanded
macro graph or general absence of semantic bugs.

Receipts:
`.gitnexus/rust-jax/leader-workspace-mesh-dataclass-integrated-summary-20261213.json`
and `.gitnexus/rust-jax/leader-mesh-dataclass-integrated-gates-verified-20261213.json`.

## State verification and limits

The root controller is `.degraph/mesh-topology-completion-20261213.mjs`.
Its frozen before artifact is distinct from the cancelled foundation request.
Its self-test rejects wrong node, edge and immutable-reference states before
any mutation. Only successful scoped MCP operations followed by verification
of every persisted node/edge and unchanged source/reference/index checksums
establish closure; this document alone does not mutate state.

The earlier integration worker run reported an unretained `lru_cache_test`
failure, followed by passing focused reruns and the independent root full run.
Its cause is unresolved; concurrency interference is a hypothesis. The cache
subtree is outside this transaction and remains active. Passing reruns do not
erase that incident or establish whole-project completion.

Public mesh dispatch, dynamic handler registration, general assignment and
hybrid/process/slice assembly, native device ownership, real TPU/PJRT execution,
SourceMap, broad dataclass reflection and all other untranslated source remain
active. No Python runtime or oracle was executed. No native backend or
Python-free clean-host build is established by host-provider tests.
