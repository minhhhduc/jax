# JAX 0.12.1 source inventory

This inventory records the tracked upstream source at the pinned JAX 0.12.1
checkout (`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`). The complete per-file
mapping is in [source-inventory.json](source-inventory.json). Upstream paths in
that file are relative to the ignored `jax/` checkout; Rust paths are relative
to this repository.

## Counts

| Category | Count | Status |
| --- | ---: | --- |
| Tracked upstream files | 2,050 | Reference baseline |
| `.py` files | 1,086 | 1 scoped verified slice; remaining entries active |
| `.pyi` files | 46 | `active` (remaining/unverified) |
| Notebooks | 41 | `active` (remaining/unverified) |
| Notebooks with Python content | 40 | 37 have code cells; 3 have only Markdown Python fences |
| Notebook code cells | 888 | `active` (remaining/unverified) |
| Notebook Markdown Python fences | 104 | `active` (remaining/unverified) |
| Documentation files with Python fences | 101 | `active` (remaining/unverified) |
| Documentation Python fences | 806 | `active` (remaining/unverified) |

Every source, notebook, embedded-code, and generated/template record is
currently `active`. The project convention is `active = remaining or
unverified` and `deactive = translated and verified`; no entry is deactivated
without Rust-side verification.

## Mapping rules

- `jax/__init__.py` maps to `src/lib.rs`.
- Other files under upstream `jax/` map to `src/` while preserving their
  relative path and replacing `.py`/`.pyi` with `.rs`.
- All paths outside upstream `jax/` preserve their directory and replace
  `.py`/`.pyi` with `.rs`.
- Package `__init__.py` and `__init__.pyi` files merge into `mod.rs`.
- Notebook candidates map to a same-relative `.rs` translation artifact;
  Markdown/RST Python fences map in place in their source document.
- Generated/template candidates remain at their source location unless they
  are Python files, which follow the normal `.rs` mapping. Their generation
  provenance and Rust replacement are not yet verified.

## Embedded and generated coverage

The inventory includes all 41 notebooks and all 101 tracked documentation
files containing Python fences. Four notebooks have no code cells:

- `docs/pallas/gpu/quickstart.ipynb`
- `docs/pallas/tpu/quickstart.ipynb`
- `docs/pallas/tpu/sparsecore.ipynb`
- `jax/experimental/jax2tf/JAX2TF_getting_started.ipynb`

The first three still contain Markdown Python fences; the last has no detected
Python content. Generated/template candidates are explicitly recorded in the
JSON, including `serialization_generated.py`, the two JAX2TF `.template`
files, MLIR stub-generation inputs, and `tests/generated_fun_test.py`.

These records expose the remaining gaps: notebook bodies and documentation
examples have no verified Rust equivalents; generated-output provenance and
non-Python replacements are unverified; and shell, CI, Bazel, and other
non-`.py` files that merely mention Python require a separate semantic audit.

## Depgraph coverage

The requested full-reference graph is `jax-v0-12-1-full`, from
`.degraph/requests-jax-v0-12-1-full.json`. No completed
`.degraph/graphs/g-jax-v0-12-1-full/` directory was present at the last check.
After confirming the interrupted session `94685` had stopped, the coordinator
preserved its stale lock and restarted the full scan in session `72264`.
That session exited with code 1 without publishing a full graph. Recovery is
assigned separately; see `graph-recovery.md` when available. Full coverage is
**pending**; no full-graph
node/edge counts or completion are inferred.

The preserved partial reference graph is
`jax-v0-12-1-interpreters` (7 files, 5,540 nodes, 7,393 edges), covering only
`jax/jax/_src/interpreters`. It is not evidence of full-repository coverage.

A separate Rust GitNexus index now exists at `.gitnexus/rust-jax`, with alias
`rust-jax`. Its coverage query lists all 9 current Rust files and no `jax/`
files. Its structural check reports complete cycle enumeration and zero
cycles. Semantic review findings remain tracked in [progress](progress.md).

Three verified source slices (FrozenDict, cache interface, and internal
monitoring) are deactive in the separate three-file foundation working graph.
Inventory entries record graph/node and verification receipts;
reconciliation with the pending full graph remains active. Reference graph
states remain unchanged.
