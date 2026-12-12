# Dtypes core migration contract

Status: bounded implementation contract for the pinned JAX 0.12.1 checkout.
The upstream checkout is `jax-v0.12.1` at
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`. The canonical full graphs are
`jax-v0-12-1-full-reference-20261211` and
`jax-v0-12-1-full-working-20261211`, both all-active. The local GitNexus
helper is the required route for explicit `jax`/`rust-jax` queries; an
unrelated default MCP registry is not evidence for Rust coverage.

## Owned files and source surface

- Source: `jax/jax/_src/dtypes.py` (1249 lines in the pinned checkout).
- Rust module: `src/_src/dtypes.rs`.
- Focused checks: `tests/dtypes_test.rs`.
- Shared wiring (`src/_src/mod.rs`) is coordinator-owned; it must export the
  module before integration tests compile. No Cargo dependency is required.
- Related source contracts inspected read-only: `_src/config.py`,
  `_src/core.py`, `_src/typing.py`, and `_src/effects.py`.

The implementation slice is the dtype metadata and promotion foundation:
the builtin and pinned `ml_dtypes` catalog, default dtype selection,
canonicalization, scalar weak/strong classification, subtype/kind checks,
promotion, result type, safe casts, item-size metadata, and the concrete
extended-dtype hooks needed by those operations. Array storage, tracing,
abstract values, native lowering, and backend algorithms remain active.

`to_floating_dtype` follows the source `ml_dtypes.finfo(...).dtype` contract:
complex32/bcomplex32 map to float16/bfloat16, complex64/complex128 map to
float32/float64, mapped integer/bool inputs use the source float32/float64
table, and int1/int2/uint1/uint2/float0/string return a typed invalid-dtype
error rather than succeeding as integer or string outputs. `to_complex_dtype`
retains the source's separate rule (complex64 unless the inexact dtype is
float64 or complex128).
The provider's published type description also identifies complex32 as
float16-based and bcomplex32 as bfloat16-based:
https://github.com/jax-ml/ml_dtypes/blob/main/README.md.

Unsupported `to_floating_dtype` inputs use the dedicated
`DtypeError::Finfo(FinfoValueError)` ValueError-family adapter. Its provider
message retains the source `data type ... not inexact` wording and the inner
error is exposed through Rust error chaining; `DtypeError::InvalidDtype` remains
reserved for dtype-coercion/type-like invalid paths.
The six closed-catalog provider displays are pinned as follows: int1/int2 and
uint1/uint2 use `<class 'ml_dtypes.<name>'>`, float0 uses `<class
'numpy.void'>`, and string uses `<class 'str'>`; Rust does not infer a
different StringDType class representation.

## Rust representation

`DType` is a closed, source-visible enum for the complete pinned catalog:
bool, signed/unsigned 1/2/4/8/16/32/64-bit integers, bfloat16, float4/6/8
variants, float16/32/64, complex32/bcomplex32 where provided by the pinned
provider, complex64/128, `float0`, and string. Sub-byte and extended values
are distinct enum variants; equal host layouts are never conflated. `DType`
implements `Display`, with names matching NumPy/JAX spelling, and converts to
the existing `effects::DtypeValue` for `ShapeDtype` metadata. No second dtype
value-erasure type is introduced.

`DTypeKind::Float0` and `DTypeKind::String` are hidden Rust metadata tags for
the closed catalog. Public `isdtype`/`issubdtype` reject those tags by
returning false, matching the absence of named source categories; they are
not claimed as JAX public kind names.

`effects::ShapeDim` remains the shared shape-dimension protocol. Dtypes do not
define a parallel dimension enum. Extended dtypes use an explicit
`ExtendedDType` value plus the `ExtendedDTypeOwner` source-operation trait
exposing physical element metadata, tangent dtype, and conversion permission.
Equality retains concrete owner identity and all owner values, rather than
using the display name alone. The bounded `PrimalTangentDType` owner is
source-defined; arbitrary backend opaque handles and universal subclass
defaults are not part of this slice.

Host scalar inputs are represented distinctly as weak `int`, `float`, and
`complex` nodes. `bool` is a strong bool dtype, as in the source lattice.
`DTypeInput` preserves whether a dtype is an explicit strong specifier, a weak
host scalar, a pre-existing array/literal descriptor, or an extended value. An
`ArrayDType` carries its dtype and weak-type bit; pre-existing x64 arrays are
not narrowed merely because x64 is disabled. It does not infer weakness from
matching bit layouts.

## Configuration/provider contract

The source reads process/context state from `config.enable_x64`,
`config.explicit_x64_dtypes`, and `config.numpy_dtype_promotion`. Rust config
is not translated yet. Dtype operations therefore accept an explicit,
copyable `DtypeConfig` value (or an equivalent caller-owned provider once the
config module exists):

- `enable_x64: bool`, defaulting to source `false` only in the explicit
  default constructor;
- `explicit_x64_dtypes: Warn | Error | Allow`, default `Warn`;
- `numpy_dtype_promotion: Standard | Strict`, default `Standard`.
- `available_dtypes`, supplied by the installed/native dtype provider; the
  default catalog includes all source names, while a provider can omit
  optional ml_dtypes entries.

No operation claims that x64 is permanently disabled, and no operation reads
global mutable state. A future config adapter can supply the same values
without changing dtype semantics. Explicit x64 `Warn` routes through the
existing `deprecations::warn_with_category(..., "UserWarning", ...)` provider;
provider filter/error results are preserved as typed dtype errors.

## Promotion contract

The standard and strict DAGs follow `_type_promotion_lattice` in the pinned
source, including weak scalar nodes, provider-conditional int1/uint1 edges,
narrow integer isolation, custom float
and complex isolation, and the x32 `u32` edge that avoids producing a 64-bit
result. Promotion computes a unique least upper bound and returns
`TypePromotionError` when none exists. Error text identifies strict mode or
the unsupported 4/6/8-bit float, narrow integer, or custom-complex family.
`lattice_result_type` and `result_type_with_weak_flag` retain the weak-type
flag. Their result is a source-specific builtin-or-extended `DtypeResult`;
identical extended values pass through the trivial source branch, while
unequal extended values have no implicit path. The compatibility helper
`lattice_builtin_result_type` is explicitly builtin-only. Weak results use
the configured default width for their kind. `safe_to_cast` delegates to the
same promotion rules and never uses host-language casts as a substitute.
The source-facing lattice/result APIs return `DtypePromotionError`, preserving
whether failure came from explicit dtype validation (`DtypeError`, including
warning-as-error) or from the separate `TypePromotionError` family. Direct
`promote_types` continues to return the latter family and bypasses explicit
dtype canonicalization, matching the source call path.

## Provider requirements and active remainder

- `config.rs` must eventually provide the three state values and context
  semantics; this contract does not add config stubs.
- `typing.rs` must eventually expose the public `DTypeLike`, `Shape`, and
  array protocols. The Rust core uses concrete enums/traits locally until
  that provider is translated.
- `core.rs` must consume `ExtendedDTypeRules` for physical shape/element
  lowering and weak-type metadata; this contract does not fabricate a core
  `ShapedArray`.
- Native `ml_dtypes` bit-level representations and numeric kernels remain a
  native/provider boundary. This module carries names, categories, widths,
  and promotion behavior only.
- Optional provider values (`int1`, `uint1`, `float8_e5m3fnu`, `float4`, and
  custom complex variants) are represented as catalog entries, but promotion
  only includes entries present in `DtypeConfig::available_dtypes`.
- Explicit-x64 diagnostics retain the source `fun_name` context, warning
  category (`UserWarning`), stack level, and shared warning-filter promotion
  into `DtypeError::Warning`.
- Source function and bang-macro forms share the same canonical implementation
  through `src/macros/_src/dtypes.rs`; macros do not own a second catalog or
  promotion path.

## Function/decorator map

The source `@export` decorators on dtype public functions map to ordinary Rust
`pub` functions in the preserved module path; they do not require a runtime
decorator. The source `@functools.cache` on `short_dtype_name` maps to the
module's bounded `OnceLock<Mutex<HashMap<...>>>` cache keyed by the complete
source dtype value (including extended owner identity). This is an implemented
cache, not a claim that a generic decorator exists. All included public
functions have matching `jax::macros::_src::dtypes` bang forms that forward to
the canonical function and evaluate each expression once. The source private
`_canonicalize_dtype` cache remains an explicit active remainder. The
represented `_least_upper_bound` cache is implemented as a private bounded
512-entry Rust LRU keyed by promotion mode, x64 state, provider catalog, and
ordered nodes including duplicates; successful values are cached and errors
are not. This is source-specific and does not establish a generic cache
decorator or claim `_canonicalize_dtype` coercion behavior.
- Canonicalize-value registration, array value extraction, warnings, and
  public re-exports remain active until their owning modules are translated.

## Verification contract

`tests/dtypes_test.rs` must pin: default widths for x32/x64; x64
canonicalization; exact distinction between weak and strong host scalars;
sub-byte and extended names/categories; standard and strict promotion
examples (including expected failures); result weak flags; safe casts; and
conversion into `effects::DtypeValue`/`ShapeDim`-backed `ShapeDtype`. Tests use
no Python runtime or oracle.

