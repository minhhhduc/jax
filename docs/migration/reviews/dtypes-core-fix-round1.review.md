# Dtypes core fix round-2 review

Status: bounded read-only re-review, 2026-12-11. This review covers the
follow-up report in `dtypes-core.author-fixes.md` against the pinned JAX
0.12.1 source (`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`). No production Rust,
test, Cargo, config, graph, or working-state files were changed. The only
repository artifact written by this worker is this review.

## Checks and evidence

- `cargo test --test dtypes_test`: 16 passed.
- `cargo clippy --test dtypes_test -- -D warnings`: passed.
- `rustfmt --edition 2024 --check src/_src/dtypes.rs tests/dtypes_test.rs src/macros/_src/dtypes.rs`: passed.
- A temporary adversarial integration fixture (removed after the run) showed
  two source mismatches: explicit `Int64` under `ExplicitX64Mode::Error` is
  accepted by `result_type`, and repeated explicit `Int64` is returned as
  `Int64` by `lattice_result_type` under x32. A second temporary case showed a
  weak `ArrayDType::Bool` returns `(bool, true)` instead of `(bool, false)`.
- Upstream GitNexus was queried through `.gitnexus/query-mcp.mjs` with
  `repo: "jax"`. The pinned repository is at the source commit above (1,816
  files, 65,337 nodes, 170,934 edges); FTS is unavailable. The canonical local
  depgraph receipt is `.degraph/canonical-store-location-verification-20261211.json`:
  `jax-v0-12-1-full-reference-20261211` and `jax-v0-12-1-full-working-20261211`
  both report 285,534 nodes and 355,147 edges, all active, revision
  `1b023c38462339b73882e2563159e44a09e4212176c07bad04a3925a7fbb9e00`.
  The guarded Rust GitNexus refresh receipt
  `.gitnexus/rust-jax/analyze-rust-guard.last.json` passed at
  `2026-12-10T18:18:39Z` before this fix round (`111` files, `2,005` nodes;
  upstream hashes unchanged). A direct `repo: "rust-jax"` context query found
  `src/_src/dtypes.rs::result_type` at lines 1362-1367 and its local
  `safe_to_cast` caller. This is pre-fix graph evidence only; no Rust refresh
  was run concurrently with the author's current edits.

## Findings

### P1 — Explicit-x64 policy is still bypassed in result/lattice paths

`result_type_with_weak_flag` (`src/_src/dtypes.rs:1334-1359`) canonicalizes
every `DTypeInput::Strong` with `canonicalize_dtype`, except in `Allow` mode.
It never calls `canonicalize_explicit_dtype_with_name`, so `Warn` emits no
warning and `Error` returns `Ok(Int32)` for an explicit `Strong(Int64)` under
x32. The source `result_type` first reaches `lattice_result_type`, whose
`_dtype_and_weaktype` calls `dtype`; the explicit dtype path invokes
`_maybe_canonicalize_explicit_dtype(..., "dtype")` (`jax/jax/_src/dtypes.py:1000-1021,
1035-1073`). The source therefore warns or errors for the same explicit input.

`lattice_result_type` itself (`src/_src/dtypes.rs:1313-1318`) does not
canonicalize strong inputs at all. Repeated `Strong(Int64)` consequently
returns `Int64` through the trivial shortcut, while source dtype canonicalizes
both explicit inputs before the repeated-dtype branch (`jax/jax/_src/dtypes.py:1092-1117`).
The existing `ArrayDType` distinction is correct and must remain: source JAX
arrays are intentionally not canonicalized (`dtypes.py:1062-1066`).

This must be fixed without routing `promote_types` through explicit
canonicalization. Upstream `promote_types` calls `_least_upper_bound` directly
(`dtypes.py:924-971`), while `result_type` calls `lattice_result_type`; the
GitNexus caller query confirms the latter is used by array constructors and
NumPy dtype utilities. Preserve the approved caller-owned `DtypeConfig` seam;
do not add fake global/native config storage.

### P1 — The source bool weak-flag quirk is not preserved

`lattice_node` maps a weak `ArrayDType` through `weak_scalar_for_dtype`
(`src/_src/dtypes.rs:832-846`), and the one-input/repeated-input paths mark any
weak array as weak (`src/_src/dtypes.rs:1219-1227, 1248-1255`). A temporary
adversarial case for `ArrayDType::weak(DType::Bool)` returned
`(DtypeResult::Builtin(Bool), true)`. The pinned source deliberately suppresses
the flag for bool at the end of `lattice_result_type`:
`(out_dtype != bool_) and out_weak_type` (`jax/jax/_src/dtypes.py:1092-1117`).
This affects callers such as tensor contractions that consume the weak flag,
even though the dtype value itself remains bool. Preserve the all-weak
standard/strict behavior while reproducing this bool-specific result flag.

### P2 — Category helpers expose non-source Float0/String categories

Rust adds `DTypeKind::Float0` and `DTypeKind::String`, and
`issubdtype`/`isdtype` compare them as ordinary categories
(`src/_src/dtypes.rs:257-267, 747-788`). The source intentionally puts StringDType
in `_jax_dtype_set` but not `_jax_types` or `_dtype_kinds`, and likewise does
not expose Float0 as a named `_dtype_kinds` category
(`jax/jax/_src/dtypes.py:636-653, 669-708`). Thus the Rust public helper
surface currently claims category matches that the source rejects or does not
name. Either keep these as explicitly Rust-only metadata categories or align
the public `isdtype`/`issubdtype` behavior and add source-derived tests; do not
claim full helper parity while leaving this distinction implicit.

### P1 — Function/bang macro parity remains incomplete for the included API

`src/macros/_src/dtypes.rs` currently provides bang forms only for
`result_type`, `promote_types`, and `short_dtype_name`. The translated module
also exposes `jax_dtype`, canonicalization/diagnostic helpers, item-size and
conversion helpers, scalar conversion, validity/category checks,
`lattice_result_type`, `result_type_with_weak_flag`, and `safe_to_cast`
(`src/_src/dtypes.rs:601-781, 1313-1413`). Requirements R-10/R-11 and the
dtypes contract require function and function-like forms to share the same
implementation where the function API is included. The three existing macros
forward correctly, but their presence does not establish parity for the other
included functions. Add the missing forms or narrow/document the owned API
surface before marking this slice complete.

## Prior-finding disposition

| Round-1 finding | Disposition |
| --- | --- |
| Explicit-vs-array origin and result weak flag | Array origin and `DtypeResult` are addressed; explicit canonicalization/diagnostic routing and bool weak-flag semantics remain open (P1 findings above). |
| Extended result and owner identity | Addressed for singleton/repeated identical values and unequal values; the bounded owner trait plus `PrimalTangentDType` is appropriate. No arbitrary Python subclass protocol or generic VM is claimed. |
| Provider-absence singleton/repeated shortcut | Addressed by availability checks before trivial returns; focused tests pass. |
| Narrow integer conversion table | Addressed for `to_inexact_dtype`; focused tests cover the int1/2 and uint1/2 boundary. |
| Optional standard int1/uint1 lattice edges | Addressed in implementation; present/absent provider behavior is covered for int1 and the code inserts both edges conditionally. |
| `fun_name`, warning category, stacklevel, warning-as-error | The direct explicit canonicalizer now preserves context and routes through the shared warning provider; focused tests pass. The result/lattice callers still bypass that helper, so source-facing explicit requests remain covered by P1 above. |
| Extended `short_dtype_name` and category/helper parity | Extended names are preserved. Float0/String category behavior remains an explicit parity gap (P2 above). |
| Decorator/macro boundary | Three forwarding bang macros now exist, but this is not all-function parity. The source `@export` entries and `@functools.cache` on `short_dtype_name` have no dtypes-specific map entries or equivalent cache/export evidence. The canonical map's existing cache/classmethod rows are source-specific and do not authorize a generic decorator implementation. |

## Configuration and native boundary

The explicit `DtypeConfig` provider seam is approved by
`docs/migration/contracts/dtypes-core.md`. The config-state contract correctly
keeps native `config_ext.Config` storage and x64 hooks as active integration
work; this review does not request a disconnected Rust TLS/array-native
replacement. Native ml_dtypes storage, value canonicalization, public exports,
and translated dtype callers remain active scope rather than green status.

## Residual limits

The Rust GitNexus index is fresh only as of the guarded pre-fix receipt above;
no post-fix refresh, native provider, translated tensor-contraction caller, or
Python runtime oracle was used. The focused Rust tests, source line comparison,
and adversarial fixtures establish the findings above; they do not prove
complete dtype or backend equivalence.
