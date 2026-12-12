# Depgraph full-scope recovery

Status: recovery evidence is recorded; no full-scope translation completion is
claimed.

## Baseline and inventory gate

The reference checkout is detached at JAX `v0.12.1`, commit
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`. The tracked inventory contains
2,050 files: 1,086 `.py`, 46 `.pyi`, and 41 notebooks (40 notebooks contain
detected Python). The inventory also records 101 documentation files with 806
Python fences. Notebook and embedded-code coverage remains a separate gate;
file-node counts alone cannot satisfy it.

## Reproducible failed scan

The request in
`.degraph/requests-jax-v0-12-1-full.json` asked the project-local MCP helper
to scan `D:/work/projects/rust-jax/jax` as `jax-v0-12-1-full`, then query its
info. The helper sets a per-call timeout of 1,800,000 ms (30 minutes). The
recorded output contains only the initial `list_graphs` response; the following
`scan_project` call failed with:

```
McpError: MCP error -32001: Request timed out
data: { timeout: 1800000 }
```

No `jax-v0-12-1-full` graph was published in the project-local store. The
existing stale lock at `.degraph/graphs/.locks/jax-v0-12-1-full.lock` was
preserved. There was no running process for that scan when checked. The
interpreter and foundation graphs are unchanged.

## Connected full-graph candidate

The connected depgraph store independently exposed a graph named `jax`:

| Field | Observed value |
| --- | --- |
| source | `D:/work/projects/rust-jax/jax` |
| nodes | 279,857 active / 0 deactive |
| edges | 478,850 active / 0 deactive |
| file nodes in exported graph | 1,131 = 1,085 `.py` + 46 `.pyi` |
| notebook file nodes | 0 |

The graph includes `.pyi` (for example `jax/_src/basearray.pyi`) and source
outside `jax/` (for example `tests/api_test.py` and a `.github` script), but
does not include notebook nodes. More importantly, comparing its exported file
set with the pinned checkout found 22 tracked `.py` paths absent from the graph
and 21 graph paths absent from the checkout. The absent checkout paths are:

```
build/build.py
build/check_copyright.py
build/portserver.py
build/rocm/dev_build_rocm.py
build/rocm/run_single_gpu.py
build/rocm/tools/build_wheels.py
build/rocm/tools/fixwheel.py
build/rocm/tools/get_rocm.py
build/rocm/tools/libc.py
build/rocm/tools/symbols.py
build/tools/command.py
build/tools/utils.py
build/update_requirements_uv.py
jax/_src/lib/triton.py
jax/_src/pallas/triton/__init__.py
jax/_src/pallas/triton/core.py
jax/_src/pallas/triton/lowering.py
jax/_src/pallas/triton/pallas_call_registration.py
jax/_src/pallas/triton/primitives.py
jax/experimental/pallas/triton.py
jaxlib/triton/__init__.py
jaxlib/triton/dialect.py
```

The converse (graph paths with no matching tracked checkout path) is:

```
.github/workflows/scripts/upload_workflow_logs.py
benchmarks/constants_benchmark.py
jax/_src/execution_options.py
jax/_src/internal_test_util/export_back_compat_test_data/oneapi_cholesky_solver_potrf.py
jax/_src/internal_test_util/export_back_compat_test_data/oneapi_eigh_solver_syev.py
jax/_src/internal_test_util/export_back_compat_test_data/oneapi_lu_pivots_to_permutation.py
jax/_src/internal_test_util/export_back_compat_test_data/oneapi_lu_solver_getrf.py
jax/_src/internal_test_util/export_back_compat_test_data/oneapi_qr_solver_geqrf.py
jax/_src/internal_test_util/export_back_compat_test_data/oneapi_svd_solver_gesvd.py
jax/_src/internal_test_util/export_back_compat_test_data/oneapi_threefry2x32.py
jax/_src/internal_test_util/export_back_compat_test_data/oneapi_tridiagonal_solver_sytrd.py
jax/_src/rng_order.py
jax/experimental/donation_recovery.py
jax/extend/dtypes.py
tests/async_dus_test.py
tests/donation_recovery_test.py
tests/double_word_test.py
tests/execution_options_test.py
tests/lax_nd_loop_test.py
tests/numerics/truncnorm_test.py
tests/rng_order_test.py
```

The `.pyi` count also matches numerically but not by identity: the checkout's
`jaxlib/mlir/_mlir_libs/_triton_ext.pyi` is absent from the graph, while the
graph contains `jaxlib/_jax/donation_recovery.pyi`, which is absent from the
checkout.

For bounded dispatch, the connected graph reports
`file:jax/_src/hardware_utils.py` as active with ten owned children, including
`TpuVersion`, `get_shm_size_in_mb`, `has_visible_nvidia_gpu`,
`num_available_amd_gpus`, `num_available_tpu_chips_and_device_id`, and
`transparent_hugepages_enabled`; all sampled ownership edges are active. Its
incoming edge is the `folder:jax/_src` ownership edge. This is navigation
evidence only and does not authorize a status mutation or establish that the
candidate graph matches the release baseline.

Therefore `jax` is useful recovery evidence, but it is not yet verified as an
exact release-baseline graph. It must not be used as proof of complete
coverage or mutated until the source-set mismatch is resolved. A read-only
export was preserved at
`.degraph/graphs/jax-connected-full.graph.json` (SHA-256
`3B47454DE8918A74DDB2D94ED306E906CF87F31E26FF0B749001656CD90B8306`). Local
copies were imported as `jax-v0-12-1-full-connected-baseline` and
`jax-v0-12-1-full-working`; both remain all-active and are explicitly pending
baseline reconciliation.

## Bounded scan evidence

After the monolithic timeout, bounded project-local scans were run one at a
time with no exclusions other than `.git`. These graphs are diagnostic slices,
not a replacement full-scope graph:

| graph | root | nodes | edges |
| --- | --- | ---: | ---: |
| `jax-v0-12-1-recovery-jax-root` | `jax/` root-level Python files | 146 | 169 |
| `jax-v0-12-1-recovery-example-libraries` | `jax/jax/example_libraries` | 615 | 780 |
| `jax-v0-12-1-recovery-src-pallas` | `jax/jax/_src/pallas` | 22,616 | 31,491 |
| `jax-v0-12-1-recovery-src-internal-test-util` | `jax/jax/_src/internal_test_util` | 1,227 | 1,483 |
| `jax-v0-12-1-recovery-src-scipy` | `jax/jax/_src/scipy` | 7,946 | 8,957 |

The remaining exploratory batch was stopped after the connected candidate was
found. Its `jax-v0-12-1-recovery-src-lax.lock` was preserved; no live scan
process remained. These slices do not establish complete source coverage and
must not be deactivated as a substitute for the full working graph.

## Fresh exact-checkout partition scans

After the recovery decision to partition the exact `jax` checkout, thirty-one new
bounded scans were run one at a time through the project-local
`.degraph/query-mcp.mjs` helper. The checkout was verified at
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`; each new graph is all-active and
the immutable baseline/foundation graphs were not changed.

| graph | source partition | files in checkout | nodes | edges | verified revision |
| --- | --- | --- | ---: | ---: | --- |
| `jax-v0-12-1-partition-src-clusters-20261210` | `jax/jax/_src/clusters` | 7 `.py` | 332 | 441 | `3a45ed5a0060...` |
| `jax-v0-12-1-partition-src-thunky-20261210` | `jax/jax/_src/thunky` | 2 `.py` + `BUILD` | 878 | 1,056 | `c72fe3d85cde...` |
| `jax-v0-12-1-partition-src-extend-20261210` | `jax/jax/_src/extend` | 2 `.py` | 12 | 11 | `90f1c6a3d4f2...` |
| `jax-v0-12-1-partition-src-image-20261210` | `jax/jax/_src/image` | 2 `.py` | 145 | 176 | `92a91deee7cd6...` |
| `jax-v0-12-1-partition-src-nn-20261210` | `jax/jax/_src/nn` | 3 `.py` | 656 | 737 | `c10f40b0116f...` |
| `jax-v0-12-1-partition-src-ops-20261210` | `jax/jax/_src/ops` | 3 `.py` | 234 | 248 | `eeadc4d99459...` |
| `jax-v0-12-1-partition-src-cudnn-20261210` | `jax/jax/_src/cudnn` | 4 `.py` | 2,161 | 2,403 | `b6eee414c42c...` |
| `jax-v0-12-1-partition-src-state-20261210` | `jax/jax/_src/state` | 6 `.py` | 1,675 | 2,150 | `f846793398cc...` |
| `jax-v0-12-1-partition-src-root-20261210` | `jax/jax/_src` root files | 92 `.py` + 1 `.pyi` + `BUILD` | 23,689 | 34,511 | `f59695c14386...` |
| `jax-v0-12-1-partition-jax-root-20261210` | `jax/jax` root files | 27 `.py` + `BUILD`/`py.typed` | 146 | 169 | `76c53ffe28e4...` |
| `jax-v0-12-1-partition-example-libraries-20261210` | `jax/jax/example_libraries` | 3 `.py` + `BUILD`/`README.md` | 615 | 780 | `0f3cfb263f9a...` |
| `jax-v0-12-1-partition-jax-interpreters-20261210` | `jax/jax/interpreters` | 7 `.py` | 16 | 15 | `aea78b367ca3...` |
| `jax-v0-12-1-partition-jax-extend-20261210` | `jax/jax/extend` | 28 `.py` + 3 `BUILD` | 50 | 50 | `92be8be1f2ec...` |
| `jax-v0-12-1-partition-jax-image-20261210` | `jax/jax/image` | 1 `.py` | 2 | 1 | `14c2664b7550...` |
| `jax-v0-12-1-partition-jax-lax-20261210` | `jax/jax/lax` | 2 `.py` | 7 | 6 | `a14c3e585cbd...` |
| `jax-v0-12-1-partition-jax-lib-20261210` | `jax/jax/lib` | 1 `.py` | 2 | 1 | `d9b76eff2989...` |
| `jax-v0-12-1-partition-jax-ops-20261210` | `jax/jax/ops` | 1 `.py` | 2 | 1 | `0ca7ed22e6c0...` |
| `jax-v0-12-1-partition-jax-nn-20261210` | `jax/jax/nn` | 2 `.py` + 1 `.pyi` | 155 | 154 | `d71b85a5b60f...` |
| `jax-v0-12-1-partition-jax-numpy-20261210` | `jax/jax/numpy` | 3 `.py` + 1 `.pyi` | 1,677 | 1,681 | `f392324d2f05...` |
| `jax-v0-12-1-partition-jax-pallas-20261210` | `jax/jax/pallas` | 5 `.py` + `BUILD` | 28 | 27 | `61244ba2d6f8...` |
| `jax-v0-12-1-partition-jax-scipy-20261210` | `jax/jax/scipy` | 42 `.py` | 57 | 56 | `49da87c26155...` |
| `jax-v0-12-1-partition-src-debugger-20261210` | `jax/jax/_src/debugger` | 6 `.py` | 407 | 623 | `f8752288a597...` |
| `jax-v0-12-1-partition-src-export-20261210` | `jax/jax/_src/export` | 6 `.py` + `serialization.fbs` | 2,735 | 4,188 | `3a56622c53f8...` |
| `jax-v0-12-1-partition-src-internal-test-util-20261210` | `jax/jax/_src/internal_test_util` | 61 `.py` | 1,227 | 1,483 | `0b1634698282...` |
| `jax-v0-12-1-partition-src-lib-20261210` | `jax/jax/_src/lib` | 5 `.py` + 1 `.pyi` + `BUILD` | 112 | 114 | `b09d290c9610...` |
| `jax-v0-12-1-partition-src-lax-20261210` | `jax/jax/_src/lax` | 27 `.py` | 17,250 | 21,194 | `edf3feeee43b...` |
| `jax-v0-12-1-partition-src-pallas-20261210` | `jax/jax/_src/pallas` | 65 `.py` + 7 `BUILD` | 22,616 | 31,491 | `8238e518eec3...` |
| `jax-v0-12-1-partition-src-random-20261210` | `jax/jax/_src/random` | 9 `.py` | 3,236 | 4,096 | `ac35c003ff55...` |
| `jax-v0-12-1-partition-src-scipy-20261210` | `jax/jax/_src/scipy` | 50 `.py` | 7,946 | 8,957 | `cbf7c1f95441...` |
| `jax-v0-12-1-partition-src-third-party-20261210` | `jax/jax/_src/third_party` | 6 `.py` + 2 metadata files | 242 | 273 | `0e1b4d263a51...` |
| `jax-v0-12-1-partition-src-tpu-20261210` | `jax/jax/_src/tpu` | 6 `.py` | 571 | 666 | `39684e47bed5...` |
| `jax-v0-12-1-partition-jaxlib-20261210` | `jax/jaxlib` | 35 `.py` + 40 `.pyi` + 287 native/metadata | 3,873 | 4,411 | `5879d8b26616...` |
| `jax-v0-12-1-partition-checkout-root-20261210` | `jax` (checkout root) | 3 `.py` + 18 metadata/build | 85 | 86 | `764c7cb64383...` |
| `jax-v0-12-1-partition-build-20261210` | `jax/build` | 13 `.py` + 31 build/config | 727 | 910 | `d2311af706b1...` |
| `jax-v0-12-1-partition-ci-20261210` | `jax/ci` | 4 `.py` + 36 CI/config | 52 | 59 | `8ef2ac244f40...` |
| `jax-v0-12-1-partition-benchmarks-20261210` | `jax/benchmarks` | 10 `.py` + 2 config | 1,207 | 1,344 | `ec47e7e47c82...` |
| `jax-v0-12-1-partition-jax-plugins-20261210` | `jax/jax_plugins` | 10 `.py` + 15 plugin/config | 261 | 284 | `a22fdab8a296...` |
| `jax-v0-12-1-partition-cloud-tpu-colabs-20261210` | `jax/cloud_tpu_colabs` | 5 `.ipynb` + 4 assets/metadata (parser gate) | 2 | 1 | `f9cd0ca9a4f5...` |
| `jax-v0-12-1-partition-docs-20261210` | `jax/docs` | 23 `.py` + 33 `.ipynb` + 344 docs/assets (parser gates) | 4,262 | 5,603 | `94fe253b6d26...` |
| `jax-v0-12-1-partition-examples-20261210` | `jax/examples` | 19 `.py` + 2 `.pyi` + 11 native/build | 768 | 900 | `6064d8416b82...` |
| `jax-v0-12-1-partition-github-20261210` | `jax/.github` | 1 `.py` + 47 workflow/config | 97 | 127 | `ff54a5b69013...` |
| `jax-v0-12-1-partition-jax-tools-20261210` | `jax/jax/tools` | 5 `.py` + 2 config | 270 | 330 | `f47d81d1025c...` |
| `jax-v0-12-1-partition-src-interpreters-20261210` | `jax/jax/_src/interpreters` | 7 `.py` | 5,540 | 7,393 | `bdf3df370339...` |
| `jax-v0-12-1-partition-src-numpy-20261210` | `jax/jax/_src/numpy` | 24 `.py` (existing graph verified after `GRAPH_EXISTS`) | 8,274 | 10,493 | `ca38214efec0...` |
| `jax-v0-12-1-partition-experimental-root-20261210` | `jax/jax/experimental` | 24 `.py` + `BUILD`; 10 child dirs excluded | 1,589 | 1,792 | `ba87688d2731...` |
| `jax-v0-12-1-partition-experimental-array-serialization-20261210` | `jax/jax/experimental/array_serialization` | 6 `.py` + 1 config | 987 | 1,356 | `b4f7c09f0997...` |
| `jax-v0-12-1-partition-experimental-colocated-python-20261210` | `jax/jax/experimental/colocated_python` | 7 `.py` | 551 | 826 | `3f406c4db826...` |
| `jax-v0-12-1-partition-experimental-compilation-cache-20261210` | `jax/jax/experimental/compilation_cache` | 2 `.py` | 3 | 2 | `add3d9ceab06...` |
| `jax-v0-12-1-partition-experimental-key-reuse-20261210` | `jax/jax/experimental/key_reuse` | 2 `.py` | 223 | 343 | `9cd2f63c3484...` |
| `jax-v0-12-1-partition-experimental-jax2tf-20261210` | `jax/jax/experimental/jax2tf` | 40 `.py` + 1 `.ipynb` gate + 14 metadata | 4,716 | 6,218 | `af4faca5e612...` |
| `jax-v0-12-1-partition-experimental-mosaic-20261210` | `jax/jax/experimental/mosaic` | 22 `.py` + 1 config | 9,267 | 14,177 | `4cc7c66e32e1...` |
| `jax-v0-12-1-partition-experimental-sparse-20261210` | `jax/jax/experimental/sparse` | 14 `.py` | 4,387 | 5,497 | `e665a2fb42f6...` |
| `jax-v0-12-1-partition-experimental-roofline-20261210` | `jax/jax/experimental/roofline` | 3 `.py` | 432 | 623 | `ef25d8935846...` |
| `jax-v0-12-1-partition-experimental-pallas-20261210` | `jax/jax/experimental/pallas` | 42 `.py` + 2 config | 5,543 | 7,279 | `b43243278ae9...` |
| `jax-v0-12-1-partition-experimental-source-mapper-20261210` | `jax/jax/experimental/source_mapper` | 6 `.py` | 225 | 280 | `e31934bfe713...` |
| `jax-v0-12-1-partition-tests-root-20261210` | `jax/tests` | 168 `.py` + 2 metadata; 10 child dirs excluded | 82,586 | 92,511 | `3ca78f5c536a...` |
| `jax-v0-12-1-partition-tests-filecheck-20261210` | `jax/tests/filecheck` | 8 `.py` + 1 metadata | 118 | 128 | `53df9739a354...` |
| `jax-v0-12-1-partition-tests-numerics-20261210` | `jax/tests/numerics` | 11 `.py` + 1 metadata | 3,099 | 4,054 | `acf67f26ff7c...` |
| `jax-v0-12-1-partition-tests-mosaic-20261210` | `jax/tests/mosaic` | 11 `.py` + 1 metadata | 9,584 | 11,555 | `e2c5aaa64b73...` |
| `jax-v0-12-1-partition-tests-multiprocess-20261210` | `jax/tests/multiprocess` | 18 `.py` + 1 metadata | 1,460 | 1,567 | `6b27cf76bd21...` |
| `jax-v0-12-1-partition-tests-pallas-20261210` | `jax/tests/pallas` | 60 `.py` + 1 metadata | 32,692 | 39,982 | `76f6997cf4bb...` |
| `jax-v0-12-1-partition-tests-thunky-20261210` | `jax/tests/thunky` | 3 `.py` + 1 metadata | 1,370 | 1,643 | `be3869ed1acc...` |
| `jax-v0-12-1-partition-tests-third-party-20261210` | `jax/tests/third_party` | 1 `.py` + 1 metadata | 98 | 106 | `88892ae2840c...` |
| `jax-v0-12-1-partition-tests-notebooks-20261210` | `jax/tests/notebooks` | 2 `.ipynb` parser gates | 1 | 0 | `d259717cbac8...` |

The stable checkout-relative file mapping and full inventory for these
partitions is persisted in
`.degraph/partition-coverage-20261210.json`. It records all 1,086 unique
Python files, all 46 `.pyi` files, and all 41 notebook paths as explicit
parser/inventory gates, plus `BUILD`/native non-Python parser omissions
(`UNSUPPORTED: not a Python file`). The successful `.pyi` parse is tool
evidence, not permission to assume every stub or embedded format is covered.
Partition graphs only contain internal edges; imported modules and unresolved
references are listed as each partition's dependency frontier in that
manifest. The file-path inventory is accounted for, but body-level embedded
coverage and cross-partition graph reconciliation remain open, so these
partitions are not a full-scope completion substitute.

Notebook gate verification is persisted in `.degraph/notebook-cell-check-results.jsonl`:
the docs graph returns a normal Python file node (`array_refs.py`, 97 children),
while `get_node(file:JAX_demo.ipynb)` returns `NODE_NOT_FOUND`. The refreshed
extraction in `.degraph/embedded-coverage-20261210.json` accounts for all 41
notebook paths, 888 code cells, and 104 markdown Python fences. It extracted
856 analyzable notebook cells (32 opaque markdown/magic/empty cells) and
794 analyzable fences (12 opaque magic/DSL fences). Notebook fragments were
scanned in 16 fresh all-active graphs; documentation fences were scanned one
fragment at a time with exact sibling excludes. The resulting 794 fence
attempts produced 576 active-only fragment graphs and 218 persisted
`PARSE_ERROR` diagnostics in
`.degraph/embedded-fence-fragment-isolated-results-20261210.jsonl`.
These are source-body coverage facts, not a claim that opaque or invalid
fragments have graph nodes.

Embedded graph evidence and its explicit gates are summarized in
`.degraph/embedded-partition-coverage-20261210.json`. The extracted fragment
graphs preserve the original notebook cell or documentation fence ID, source
hash, and canonical upstream path in the extraction manifest. The 16 notebook
graphs contain 856 file nodes, matching the 856 analyzable code cells. No fragment
graphs are unioned: their IDs are local, and cross-fragment dependencies are
not present.

## Partition graph schema audit

The read-only audit `.degraph/audit-partition-graph-schema.mjs` checked all 64
checkout partition graphs. Each graph uses the strict `source`, `V`, and `E`
schema; all 273,230 nodes and 339,639 edges are active, and every persisted
edge endpoint exists within its own graph. The audit found 785 repeated node
IDs across partitions (for example `project:#`, `file:setup.py`, and
`folder:mosaic`). These IDs are local rather than globally canonical, and the
partition graphs omit cross-partition dependency edges. Therefore a raw `V`/`E`
union would collide and would not be a source-faithful full graph; no merge or
status mutation was attempted. The available graph import operation accepts one
strict saved graph at a time and exposes no validated multi-graph merge or
canonical-ID rewrite operation, so this collection remains a dispatch aid
rather than an R18 full-scope graph.

The raw request definitions are `.degraph/partition-*-request.json`, and the
verified graph counts/revisions are recorded in
`.degraph/partition-results-20261210.jsonl`. No scan process was active after
the last request completed; existing lock files were preserved.

## Canonical full-scope graph

The partition and embedded results were converted into one strict graph by
`.degraph/build-canonical-full-graph.mjs` from exact checkout revision
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`. The saved graph is
`.degraph/canonical-full-reference-20261210.json` and contains exactly
`source`, `V`, and `E`:

| measure | value |
| --- | ---: |
| input graphs | 656 (64 checkout partitions, 16 notebook groups, 576 fence graphs) |
| nodes | 285,534 active / 0 deactive |
| edges | 355,147 active / 0 deactive |
| duplicate canonical IDs | 0 |
| dangling parent/child/edge references | 0 |
| canonical path lookup entries | 285,534 |
| source-hash mismatches | 0 |

The immutable reference and a fresh all-active working copy were first
imported without overwriting any legacy graph into the connected MCP server's
default store. That store was not the project-local helper store; the
provenance correction and safe local repair are recorded below. The graph
contents and counts observed in that first import were:

| graph | observed revision | nodes | edges |
| --- | --- | ---: | ---: |
| `jax-v0-12-1-full-reference-20261211` | `1b023c38462339b73882e2563159e44a09e4212176c07bad04a3925a7fbb9e00` | 285,534 | 355,147 |
| `jax-v0-12-1-full-working-20261211` | `1b023c38462339b73882e2563159e44a09e4212176c07bad04a3925a7fbb9e00` | 285,534 | 355,147 |

Both graphs have all nodes and edges active; no translation status was changed.
The complete logical-to-physical mapping and SHA-256 source hashes are in
`.degraph/canonical-full-origin-manifest-20261210.json`; the machine-checkable
integrity result is `.degraph/canonical-full-graph-verification-20261211.json`.
Canonical IDs use checkout-relative paths for original files and stable
`.degraph/embedded-src-v3/...` paths for extracted fragments. The manifest
retains notebook cell/fence origin IDs separately from physical fragment
locators. Folder ownership was rebuilt beneath one `project:#` owner; no
semantic cross-partition dependency edges were invented.

The graph preserves body-level gates explicitly. It contains 856 parsed
notebook code-cell fragments and 576 successfully parsed documentation-fence
graphs. It also retains 370 active opaque file nodes: 32 opaque notebook code
cells, 104 notebook-markdown Python fences, 218 failed documentation fences,
12 extraction-opaque documentation fences, and 4 generated/template or
metadata candidates. These opaque nodes contain exact extracted/original text
and origin metadata but no fabricated function or statement nodes. The 334
parser-failure count means 218 + 12 + 104 fence failures/gates; it is not a
claim that every file path has a parsed body. The 1,086 `.py`, 46 `.pyi`, and
41 notebook paths remain accounted for separately in the inventory manifest,
with unsupported/non-Python files retained as explicit parser-policy gates.

Representative MCP checks passed for an original Python file and function,
`.pyi` file, parsed notebook cell, parsed documentation fence, and opaque
fence; `get_node` returned source chunks and `get_edges` returned valid
ownership and AST edges. The connected legacy `jax` graph and all
baseline/foundation graphs remain unchanged.

## Store-authority reconciliation and local repair

The earlier statement that the named canonical graphs were available to the
project-local helper was incorrect. The helper in
`.degraph/query-mcp.mjs` launches `depgraph-mcp.exe --root
D:/work/projects/rust-jax` with `DEPGRAPH_HOME=D:/work/projects/rust-jax/.degraph`.
Before repair, its list revision was
`8c77190f7e4d123d22cce7abecc1607edf6b9fe270697f3f2ab878a82abebcc7`; the new
dated names returned `GRAPH_NOT_FOUND`. Its legacy local full-working and
full-connected-baseline graphs were 279,857 nodes / 478,850 edges at revision
`d32387024b864c148a0f9f0f949e966c8ee6321d3d9b0bbdcfe5895bc6c0da77`.

The connected MCP process was observed as `depgraph-mcp.exe --root C:/ --root
D:/ --root E:/` (PID 99584), with named graph files under
`C:/Users/Admin/.depgraph/graphs/`. Direct connected-store info for the dated
working graph reported source `D:/work/projects/rust-jax`, revision
`1b023c38462339b73882e2563159e44a09e4212176c07bad04a3925a7fbb9e00`, and
285,534 nodes / 355,147 edges, all active. Thus the discrepancy was a store
selection mismatch, not a missing canonical serialization.

After confirming the dated names were absent locally, no local graph lock or
live helper scan was present. The existing strict canonical serialization was
then imported through the project-local helper into NEW names
`jax-v0-12-1-full-reference-20261211` and
`jax-v0-12-1-full-working-20261211`; no graph was removed, overwritten,
reparsed, or status-mutated. Both local helper `get_graph_info` calls now
report source `D:/work/projects/rust-jax`, revision
`1b023c38462339b73882e2563159e44a09e4212176c07bad04a3925a7fbb9e00`, and
285,534 active nodes / 355,147 active edges. Representative local-helper
navigation returned source chunks and active ownership/AST edges for
`file:jax/jax/_src/clusters/ompi_cluster.py` and
`file:jax/jax/_src/dtypes.py`.

The machine-readable store evidence, import requests, exact local graph-file
hashes, process details, and pre/post responses are in
`.degraph/canonical-store-location-verification-20261211.json`. Existing
legacy, baseline, foundation, connected-store, and partition graphs remain
retained and unchanged.

## Recovery status

The tool-supported full-scope reference and working graph now satisfy the
canonical-ID, ownership, source-location, and integrity gates above.
Cross-partition dependency edges are included only where present in the source
partition graphs; absent edges remain an explicit analysis limitation rather
than inferred semantics. Retain all original partition, connected, baseline,
and foundation graphs unchanged. The all-active counts above describe recovery
at import time. After verified cache-interface translation, exactly 11 working
nodes and 10 internal edges are deactive; the 12 crossing edges and every other
node remain active. The reference remains all active and its SHA-256 remains
`536f5277dcfe59144e390088c2f7bff69d5c20f7e8ccbc2acdadc5c758f62c3a`.

On resumption, the local MCP reported working revision
`d4bc23712f71dbd2fda76195657c721e070d02b8cce8d99e787cc5d03e126d6e`,
different from the historical mutation token. Root independently checked the
persisted node IDs, edge states, counts, and reference checksum; evidence is
`.degraph/leader-resume-state-verification-20261211.json`. Always obtain the
current token before mutation rather than assuming historical token identity.

After the independently reviewed util translation, root deactivated only the
53 owned nodes of eight pure sequence helpers through the local MCP. The
verified working state is now 64 deactive / 285,470 active nodes and 55
deactive / 355,092 active edges, revision
`b79d411a5a1fa9b55651287ff11586b83ac7a41181b16595b9c38ee5afb656c4`.
All 24 util crossing edges and its file parent remain active; no other node
changed completion state and the reference checksum is unchanged. Receipt:
`.degraph/util-sequences-canonical-deactivation-20261211.json`.

The next verified transaction adds only 42 reviewed util/version nodes,
retaining all prior 64. Current working counts are 106 deactive / 285,428
active nodes and 89 deactive / 355,058 active edges, revision
`312a25f3feddc56e49ed4f0a06c1c591016c02a89a81eca2fbca13c7f9fe9516`.
All ten new crossing edges and both file parents remain active; the reference
checksum is unchanged. Receipt:
`.degraph/util-round2-lib-version-deactivation-20261211.json`.

The subsequent 2026-12-12 axis/name transaction adds exactly 13 reviewed nodes
and retains all prior 106. The verified working state is 119 deactive /
285,415 active nodes and 100 deactive / 355,047 active edges, revision
`89761568db5abe691d9e91dc3dfa9a86a609f15bb0adcb83e3cc581561c6376c`.
Root checked every persisted node and edge against the exact approved ID set,
verified the unchanged immutable reference checksum, and retained all five
crossing edges and the util file parent as active. Receipt:
`.degraph/util-axis-deactivation-20261212.json`. Earlier counts above are
historical transaction checkpoints, not the current state.

The subsequent `stable_unique` transaction adds exactly two reviewed nodes
and retains the prior 119. Current verified counts are 121 deactive /
285,413 active nodes and 101 deactive / 355,046 active edges, revision
`09a55fbdb315011d3bcf85db1fa7bdbd4c965b6673e089c1e3c71eee62ce43f1`.
All node states and edge rules were checked, the reference checksum is
unchanged, and the function's containing-file crossing remains active.
`OrderedSet` and the util file were not included in this approved transaction.
Scoped Rust/native source hashes and an empty source diff from the indexed
commit establish freshness despite a documentation-only HEAD advance.
Receipt: `.degraph/stable-unique-deactivation-20261212.json`.
