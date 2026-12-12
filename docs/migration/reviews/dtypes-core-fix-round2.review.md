# Dtypes core fix round-2 review

Status: bounded read-only re-review, 2026-12-11. This review covers
`dtypes-core-fix-round2.author.md` against JAX 0.12.1 at
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`. No production Rust, tests, Cargo,
config, graph, or prior review files were changed; this is the only artifact
owned by this review.

## Verification

- Before the concurrent config edit removed `src/_src/config.rs`,
  `cargo test --test dtypes_test` passed 18 tests and
  `cargo test --lib dtypes::tests` passed 3 tests.
- `rustfmt --edition 2024 --check src/_src/dtypes.rs tests/dtypes_test.rs
  src/macros/_src/dtypes.rs` reports the owned dtype files clean.
- A no-allowance `cargo clippy --test dtypes_test -- -D warnings` and the
  whole-target `cargo fmt --all -- --check` are currently blocked by the
  concurrent config work: five `src/_src/config.rs` lints (wrong-self-
  convention/type-complexity), missing `src/_src/config.rs` referenced by
  `src/_src/mod.rs`, and formatting differences in `tests/config_test.rs`.
  The author's allowance-based whole-target result is not treated as a clean
  whole-workspace gate.
- An additional temporary all-weak standard/strict fixture could not compile
  after the config file disappeared. The source comparison below therefore
  records this as a coverage gap, not as a passing executable claim.

The pinned upstream GitNexus source query used `repo: "jax"` through
`.gitnexus/query-mcp.mjs`; its recorded source is the release commit above.
The Rust guarded refresh receipt `.gitnexus/rust-jax/analyze-rust-guard.last.json`
is pre-fix evidence (`2026-12-10T18:18:39Z`, 111 files, 2,005 nodes, 0
cycles). It is stale after the current fix, so no current full Rust graph
claim is made. No graph refresh or graph-state mutation was performed here.

## Findings

No new behavioral defect was found in the four round-1 findings after the
round-2 changes. The shared lattice front door now canonicalizes explicit
`Strong` inputs with `fun_name="dtype"`, leaves `ArrayDType` values alone, and
preserves the source error family through `DtypePromotionError`. The direct
`promote_types` path remains raw-LUB based. Final weak-flag suppression covers
bool results after singleton, repeated, and general lattice paths. The typed
`Float0`/`String` adapter returns false for unsupported public categories,
which is the appropriate Rust distinction from Python's invalid-kind
`ValueError` surface. All translated dtype helper functions now have
forwarding bang macros.

### P2 — All-weak standard/strict parity lacks an executable Rust check

The pinned source has an explicit all-weak branch for standard promotion and a
separate strict path (`jax/jax/_src/dtypes.py:1092-1117`), and its tests assert
that every pair of weak `int`/`float`/`complex` values yields a weak result
(`jax/tests/dtypes_test.py:273-294, 380-399`). Rust's `WeakScalar` enum has
only the three source weak kinds, so the current lattice is structurally
consistent for the represented inputs, and the existing test covers only the
standard `WeakScalar::Int + WeakScalar::Float` case
(`tests/dtypes_test.rs:410-445`). Add a small executable check for both
standard and strict pairs (at least int+float and int+complex) once the config
module is restored. This is a verification gap, not evidence of a failing
implementation.

### P2 — Dtype decorator mapping is in the contract but absent from the canonical map

The updated dtype contract documents source `@export` as ordinary preserved
`pub` functions and `@functools.cache` as the bounded
`OnceLock<Mutex<HashMap<...>>>` implementation. The cache implementation is
source-specific and correctly avoids claiming a generic decorator. Its key is
`DtypeResult`, so builtin values and extended values include owner type, rules,
name, equality, and hashing; lock poisoning is surfaced as an explicit panic,
and the two-lock lookup/insert sequence does not retain a lock while computing
the value. The bounded `PrimalTangentDType` owner is therefore represented
without fabricating arbitrary subclass dispatch.

However, `docs/migration/decorator-macro-map.md` still has no dtype-specific
rows for the source `@export` functions or `@functools.cache` on
`short_dtype_name` (and the source also has a private cache on
`_canonicalize_dtype`). The existing map rows for `functools.cache` and
`classmethod` refer to deprecations/sourcemap only. Add a precise dtype map
entry or explicitly link the contract as the authoritative source-specific
mapping; do not add a generic cache/export/classmethod decorator claim. No
`@classmethod` occurs in the pinned `dtypes.py` slice.

## Prior-finding disposition

| Round-1 finding | Round-2 disposition |
| --- | --- |
| Explicit Strong vs Array origin, Warn/Error/Allow behavior | Addressed at the shared `lattice_result_type` front door. Explicit Strong values use `canonicalize_explicit_dtype_with_name(..., "dtype")`; arrays remain uncanonicalized. Warning-as-error and typed error chaining are preserved. |
| `promote_types` must remain direct LUB | Addressed. It uses the raw lattice helper and does not pass explicit dtype values through x64 canonicalization. |
| Singleton/repeated/unequal extended values and owner identity | Addressed within the bounded `ExtendedDTypeOwner`/`PrimalTangentDType` contract; identical values pass through and unequal values reject implicit promotion. No arbitrary Python subclass protocol is claimed. |
| Provider availability before trivial shortcuts | Addressed; focused provider-omission tests pass in the pre-config-edit run. |
| Narrow conversion maps and optional int1/uint1 edges | Addressed in source tables and provider-conditional lattice construction; focused tests pass. |
| `fun_name`, warning category, stack level, warning-as-error | Addressed in the explicit canonicalizer and now reached by the lattice front door; direct warning-provider tests pass. |
| Bool weak result flag | Addressed for singleton/repeated/general paths by final `dtype != bool` suppression. Add strict/all-weak executable coverage as noted above. |
| Float0/String public category surface | Addressed as a typed Rust adapter: unsupported public categories return false rather than attempting Python's dynamic invalid-kind exception. |
| Function/bang macro parity | Addressed for all included dtype helper functions; forwarding macros share canonical functions and the side-effect count test checks single evaluation. |
| Cache/export/decorator boundary | Runtime cache and ordinary `pub` export mapping are bounded and source-specific. Canonical decorator-map documentation remains stale for dtype-specific rows (P2 above); this does not authorize generic decorators. |

## Boundary and residual scope

The caller-owned `DtypeConfig` seam remains approved. Native
`config_ext.Config` storage/hooks, ml_dtypes value storage, canonicalize-value
registries, array extraction, translated callers, and public re-exports remain
active work; this review neither requests nor claims fake Rust-native config or
array storage. The pre-fix Rust graph receipt and focused source/tests do not
prove native backend or complete full-scope dtype equivalence.
