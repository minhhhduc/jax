# Dtypes core fix round-3 review

Status: bounded read-only re-review, 2026-12-11. This review covers the
round-3 author report against the pinned JAX 0.12.1 source at
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`. No production Rust, tests, Cargo,
config, graph, or prior review files were changed; this is the only artifact
owned by this review.

## Verification

- `cargo check --lib --message-format short`: passed.
- `cargo check --tests --message-format short`: passed.
- `cargo test --test dtypes_test`: 21 passed.
- `cargo test --lib dtypes::tests`: 3 passed.
- `cargo clippy --all-targets -- -D warnings`: passed without allowances.
- `rustfmt --edition 2024 --check src/_src/dtypes.rs tests/dtypes_test.rs
  src/macros/_src/dtypes.rs`: passed.
- `cargo fmt --all -- --check` remains blocked by one unrelated whitespace
  difference in concurrent `src/_src/config.rs`; no dtype-owned file is
  involved and it was not edited here.
- A temporary source-derived error repro showed
  `to_floating_dtype(DType::Int1)` returns
  `DtypeError::InvalidDtype("int1")`, displayed as `dtype "int1" not
  understood`.

The source comparison covers exact all-weak standard/strict int+float and
int+complex cases now present in `tests/dtypes_test.rs:521-541`. The source
branch is `jax/jax/_src/dtypes.py:1092-1117`, with corresponding upstream weak
promotion tests at `jax/tests/dtypes_test.py:273-294, 380-399`.

Upstream GitNexus was previously queried through `.gitnexus/query-mcp.mjs`
with `repo: "jax"` at the pinned revision. The guarded Rust refresh receipt
`.gitnexus/rust-jax/analyze-rust-guard.last.json` is pre-fix evidence only
(`2026-12-10T18:18:39Z`, 111 files, 2,005 nodes, 0 cycles) and is stale after
these fixes. No graph refresh or graph-state mutation was performed here.

## Findings

### P1 — Unsupported `to_floating_dtype` inputs use the wrong error family

The conversion mappings are now source-aligned: complex32→float16,
bcomplex32→bfloat16, complex64→float32, complex128→float64, mapped integer and
bool inputs to float32/float64, and existing floating inputs unchanged. The
remaining invalid branch (`src/_src/dtypes.rs:742-783`) returns the existing
`DtypeError::InvalidDtype` for int1/int2/uint1/uint2/float0/string.

The pinned implementation calls `ml_dtypes.finfo(_dtype_to_inexact.get(...))`
(`jax/jax/_src/dtypes.py:356-366`; `finfo = ml_dtypes.finfo` at line 510).
For an unsupported non-inexact dtype, the provider delegates to NumPy finfo's
`ValueError("data type ... not inexact")` branch, not the dtype-coercion
TypeError-like `InvalidDtype` family. The temporary Rust repro observed
`InvalidDtype("int1") / dtype "int1" not understood`, which is a different
public error category and message from the source finfo failure.

The bounded contract currently says “typed invalid-dtype error,” but that must
not erase this source distinction. Add a dedicated finfo/unsupported-inexact
error variant (or an equivalent ValueError-family adapter) carrying the source
provider message, while retaining `InvalidDtype` for canonicalization and
other TypeError-like invalid dtype paths. Preserve ordinary Rust error source
chaining; do not invent a generic provider or silently accept the wrong class.

## Prior-finding disposition

| Prior item | Round-3 disposition |
| --- | --- |
| All-weak standard/strict executable coverage | Addressed. The 21-test focused suite now checks standard and strict int+float and int+complex pairs and preserves the weak flag/result. |
| Dtype-specific decorator map rows | Addressed. The canonical map now records all pinned `@export` sites, the bounded `short_dtype_name` cache, and explicitly unmapped private `_canonicalize_dtype`/`_least_upper_bound` caches. No generic export/cache/classmethod decorator is claimed; the pinned dtypes module has no classmethod. |
| `safe_to_cast` operand extraction and equality ordering | Addressed. `dtype_of_safe_cast_input` preserves explicit x64 policy, array origin, weak defaults, and extended identity; equality precedes promotion and the output is then passed as a strong result input, matching `jax/jax/_src/dtypes.py:1181-1219`. Focused tests cover arrays, weak values, extended identity, strict mode, and explicit-x64 errors. |
| Direct `promote_types` raw LUB | Preserved and still distinct from `safe_to_cast`/`result_type`. |
| Bool weak result flag and public Float0/String categories | Remain addressed from round 2; no regression found. |
| `to_floating_dtype` component-width mappings | Addressed for supported catalog values and covered by the complete conversion table. The unsupported-input error family remains open as P1 above. |
| `to_complex_dtype` fallback | Correctly retains the source's separate complex64 fallback rather than applying physical-width intuition. |

## Mapping and active boundaries

Source `@export` is represented by preserved Rust `pub` items and forwarding
bang macros; source `@functools.cache` is represented only where the map says
so, with no generic decorator implementation. Native ml_dtypes storage and
provider integration remain active. The caller-owned `DtypeConfig` seam,
native config storage/hooks, array extraction, canonicalize-value registries,
public re-exports, and translated downstream callers remain outside this
bounded review and are not completion claims.

## Precise follow-up question

Should the contract introduce a distinct ValueError-family dtype error for the
`ml_dtypes.finfo` unsupported branch, preserving `InvalidDtype` for the
TypeError-like coercion paths? The source distinction is explicit; this review
does not choose a fabricated provider representation.
