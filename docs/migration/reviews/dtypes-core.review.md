# Dtypes core review

Status: read-only review of the bounded `dtypes-core` slice, 2026-12-11.

The review compares `src/_src/dtypes.rs` and `tests/dtypes_test.rs` with the
pinned JAX 0.12.1 source at `f89b64d60e936e8612f15d8d5dd0c0003d5007fb`,
primarily `jax/jax/_src/dtypes.py`. The applicable contract is
`docs/migration/contracts/dtypes-core.md`. No Rust, test, Cargo, graph, or
working-state files were changed by this review.

At the time of this review's initial source comparison, the local depgraph
helper did not expose the named canonical graphs (`GRAPH_NOT_FOUND` in the
local store); therefore these findings were based on the checked-out source
and Rust files, not on the unrelated connected registry. The store mismatch
was subsequently repaired without reparsing or changing graph status; current
provenance is recorded in
`.degraph/canonical-store-location-verification-20261211.json`.

## Verification

`cargo test --test dtypes_test` passed: 9 tests, 0 failures. Those tests cover
defaults, weak/strong examples, explicit-x64 modes, scalar range checks,
catalog/subtype checks, basic conversions, standard/strict examples, safe
casts, and effects metadata. No clippy result is claimed.

Positive source-aligned areas include ordinary `short_dtype_name` spelling,
`supports_inf` exclusions, BigInt-backed signed scalar bounds, default x32/x64
selection, and the basic warning provider call. The focused tests do not yet
exercise the gaps below.

## Findings

### P1 — Promotion/result paths do not preserve source canonicalization and origin semantics

`src/_src/dtypes.rs:980-994` returns a singleton or repeated strong dtype
before checking provider availability or applying the source `dtype()` step.
In the source, `lattice_result_type` first calls `_dtype_and_weaktype`, and
`dtype()` canonicalizes explicit dtype objects/strings at
`jax/jax/_src/dtypes.py:1035-1073`; JAX array/literal values are deliberately
not canonicalized at `1062-1066`. Rust's single `DTypeInput::Strong` variant
cannot distinguish those two origins. The current `result_type` workaround at
`1045-1060` canonicalizes every strong input, which is correct for explicit
dtype specifiers but narrows an already-created x64 array/literal when x32 is
configured.

The public API also drops the source weak result: Rust `result_type` returns
only `DType` (`1045-1060`), while the source overload and implementation at
`1120-1151` support `return_weak_type_flag=True`; callers in
`jax/jax/_src/numpy/tensor_contractions.py:108,205,557` use that form. The
contract explicitly requires retaining the weak flag. `promote_types` itself
is intentionally a direct lattice operation in the source
(`924-971`), so it should not be “fixed” by blindly routing it through the
explicit-dtype canonicalizer; its x64 behavior must stay tied to the lattice.

Suggested bounded fix: preserve an explicit-dtype versus array/literal input
origin in the eventual input/provider seam, add the public weak-flag result
form, and add source-derived tests for singleton explicit Int64 under x32,
singleton array-origin Int64 under x32, and weak-result flags.

### P1 — Extended dtype promotion/result semantics are not represented

`DTypeInput::Extended` is unconditionally rejected by
`lattice_result_type` (`1028-1041`), and `result_type` cannot return an
`ExtendedDType` because its return type is only `Result<DType, ...>`.
The source explicitly permits a singleton or repeated extended dtype through
the trivial branches at `1092-1117`; `result_type` returns that extended value
at `1141-1151`. The fixed Rust `ExtendedDTypeRules` tuple
(`347-358`) also cannot represent the source's arbitrary extended dtype
subclass/type identity, nested extended physical element, or owner-specific
rules (`ExtendedDType` and `PrimalTangentDType` in the source).

Suggested bounded fix: obtain an approved representation/return-type decision
for extended values before changing promotion. At minimum, add tests proving
same extended identity is preserved and unequal extended identities are not
silently collapsed. Do not replace this with a generic Python VM or fabricated
backend rules.

### P2 — Provider absence is bypassed by the same-strong shortcut

`node_available` checks `DtypeConfig::available_dtypes` at
`694-698`, but the early return at `989-994` bypasses it. For example, with
`available_dtypes = &[DType::Int32]`, repeated `Strong(DType::Float8E4M3)`
currently returns `Ok(Float8E4M3)` instead of the unsupported-provider error
that the contract requires. A one-element input also reaches the lattice path
without a source-equivalent validity check. Add provider-omission tests,
including same-dtype and singleton cases, before calling this complete.

### P2 — Narrow integer conversion map is broader than the source

Rust `to_inexact_dtype` maps `Int1`, `Int2`, `Uint1`, and `Uint2` to Float32
(`538-555`). The pinned source map at `jax/jax/_src/dtypes.py:336-347`
contains bool, int4/uint4, int8/uint8, int16/uint16, int32/uint32, and
int64/uint64 only. Consequently `to_floating_dtype` and
`to_complex_dtype` inherit incorrect behavior for the 1/2-bit entries. Add
source-derived tests for every narrow integer conversion, including the
provider-present `int1`/`uint1` cases.

### P2 — Standard optional int1/uint1 lattice edges need source parity

The standard Rust lattice at `760-773` omits `Int1` and `Uint1` from the weak
integer successors. The source conditionally appends both when the provider
exposes them at `776-781` (the surrounding construction is
`730-795`). This is easy to miss because strict mode in Rust does list them.
The standard optional-provider promotion tests should cover both present and
absent configurations.

### P2 — Explicit-x64 diagnostics lack the source function context

`canonicalize_explicit_dtype` (`499-522`) has no `fun_name` parameter, so its
warning/error text cannot match `_maybe_canonicalize_explicit_dtype` at
`jax/jax/_src/dtypes.py:1000-1021` or
`check_and_canonicalize_user_dtype(..., fun_name=...)` at `1153-1179`.
The Rust warning call uses the intended `UserWarning` category and stack level
4, but there is no focused test for warning capture, stack level, or promotion
of a provider warning into `DtypeError::Warning`. Add those tests and retain
the caller context rather than hard-coding it.

### P2 — Public extended/category helper parity remains incomplete

Rust `short_dtype_name` is ordinary-enum-only; the source returns
`str(dtype)` for an `ExtendedDType` before applying the replacement chain
(`jax/jax/_src/dtypes.py:1242-1248`). Rust `DTypeKind` also exposes `Float0`
and `String` as ordinary kinds, while the source category sets intentionally
exclude those from the numeric/inexact families. These differences need
explicit API tests if the public helper surface is claimed complete.

## Decorator/macro coverage boundary

The source has `@export` on public functions such as `result_type` and
`@functools.cache` on `short_dtype_name` (`jax/jax/_src/dtypes.py:1128` and
`1242`). The current dtype Rust file contains plain functions and no verified
Rust macro equivalents. No decorator-to-macro mapping was invented in this
review; the canonical mapping/implementation decision remains an R10/R11
coverage item. The dtype implementation should not be marked fully complete
until the approved mapping and bang forms, where required by the project
contract, are evidenced by source-specific tests.

## Scope boundary

This review does not request global mutable config, array storage, tracing,
native numeric kernels, or a generic Python execution layer. The explicit
`DtypeConfig` provider seam remains the bounded contract. Native/provider
availability and public config integration remain active dependencies as the
contract states.
