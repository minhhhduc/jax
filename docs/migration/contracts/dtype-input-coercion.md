# Dtype input and coercion contract

Status: implementation-ready frontend contract for the pinned JAX 0.12.1
checkout. This document covers the input/coercion boundary around
`jax/jax/_src/dtypes.py`; it does not claim that the whole dtype module is
translated.

The source revision is JAX `jax-v0.12.1` at
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`. The relevant source ranges are
`dtypes.py:288-305` (`jax_dtype`), `376-416` (canonicalization),
`726-728` (`_dtype_and_weaktype`), `1035-1090` (`dtype`), `1092-1150`
(`lattice_result_type`/`result_type`), and `1153-1180`
(`check_and_canonicalize_user_dtype`).

## Boundary and current Rust mapping

The source has two deliberately different front doors:

* `jax_dtype(obj, align=False, copy=False)` is a NumPy-compatible dtype
  constructor used by JAX's NumPy-facing namespace. It applies only the
  default Python scalar-class mapping and extended-dtype passthrough before
  delegating to `np.dtype`.
* `dtype(x)`, `canonicalize_dtype(x)`, and
  `check_and_canonicalize_user_dtype(...)` are JAX metadata/coercion helpers.
  They classify origins, validate the JAX-supported catalog, and in selected
  paths apply x64 or explicit-x64 policy.

The bounded Rust API currently is:

```rust
pub fn jax_dtype(
    config: &DtypeConfig,
    dtype: Option<DTypeInput>,
) -> Result<DTypeInput, DtypeError>
```

`DTypeInput` is an already typed Rust adaptation used by the existing lattice:
`Strong(DType)`, `Array(ArrayDType)`, `Weak(WeakScalar)`, and
`Extended(ExtendedDType)`. In this API, `Strong` is the explicit/coerced dtype
metadata supplied to `jax_dtype`; it is not evidence that the original source
object was a Python class, a NumPy scalar class, a NumPy scalar value, or a
NumPy dtype object. The existing `DTypeLike` in `typing.rs` retains those
origins for the future provider-backed coercion boundary:
`Name`, `ScalarClass(ClassToken)`, `NumpyDType`, `Provider`, and `Extended`.
Use those existing variants and `SupportsDType`; do not add a parallel closed
input taxonomy.

The known compatibility fix is intentionally narrow: the `Strong` arm of
`jax_dtype` returns the input unchanged. It must preserve `Int64`, `Uint64`,
`Float64`, and `Complex128` under x32 mode and under every
`ExplicitX64Mode` (`Warn`, `Error`, and `Allow`). `canonicalize_dtype` and the
legacy lattice/result APIs retain their existing behavior until their own
frontend contract is approved.

## Source input origins

The first coercion step must keep these origins distinct until the source rule
for that origin has run:

| Origin | Source behavior | Rust contract/status |
| --- | --- | --- |
| `None` to `jax_dtype` | Replace with `default_float_dtype()` and then construct the provider dtype. | Current `jax_dtype` returns `Strong(default_float_dtype(config))`. |
| Python builtin scalar class (`bool`, `int`, `float`, `complex`) to `jax_dtype` | `_DEFAULT_TYPEMAP` maps `bool` to bool and the other classes to the config-dependent default int/float/complex dtype. | Current `DTypeInput::Strong` can carry the result; class identity is retained only by `DTypeLike::ScalarClass` until this mapping exists. |
| Python scalar value to `dtype` | `dtype(x)` maps the value's builtin scalar type through `python_scalar_types_to_dtypes`, then `canonicalize_dtype`. | Must not be silently treated as an explicit dtype object. `WeakScalar` is the existing lattice representation, not a complete frontend-origin record. |
| NumPy scalar class (`np.int32`, `np.float64`, or provider scalar class) | `dtype(x)` resolves `np.dtype(x)`, then applies explicit-x64 policy. | Requires `DTypeLike::ScalarClass(ClassToken)` plus a provider class resolver. `ClassToken` is identity, not a case-insensitive string alias. |
| NumPy scalar value | `dtype(x)` follows scalar/value handling and may become weakly typed according to `is_weakly_typed`. | Keep class and value origins distinct; `DTypeInput::Weak` may merge their lattice meaning only after `_dtype_and_weaktype` has classified them. |
| NumPy dtype object or string | `dtype(x)` calls `np.dtype(x)`, validates the resulting dtype against `_jax_dtype_set`/extended, and then applies explicit-x64 policy. | `DTypeLike::NumpyDType` covers already-resolved builtin metadata. Exact provider strings and aliases belong to the provider, not `DType::parse`. |
| Existing JAX array/literal/array-like with a valid `dtype` attribute | `dtype(x)` preserves registered array dtype without canonicalizing an existing x64 value; otherwise it prefers a valid `dtype` attribute and falls back to `np.result_type(x)`. | `ArrayDType` preserves dtype and weak bit. A future `SupportsDType`/`DuckTypedArray` adapter must resolve lazily and preserve getter errors. |
| Extended dtype | `jax_dtype` returns it before `np.dtype`; `canonicalize_dtype` returns it only when `allow_extended_dtype=True`; `dtype` and lattice trivial paths preserve it. | Use existing `ExtendedDType`/`DtypeResult::Extended`; no universal subclass fallback. |
| `None` to `dtype` or user-dtype validation | `dtype(None)` raises `ValueError("Invalid argument to dtype: None.")`; `check_and_canonicalize_user_dtype(None, ...)` raises `ValueError("dtype must be specified.")`. | Keep these entry-point errors distinct. |

`jax_dtype` is not the source `dtype` function. In particular, an explicit
NumPy dtype object passed to `jax_dtype` is handed to `np.dtype` and is not
sent through `_maybe_canonicalize_explicit_dtype`; this is why the explicit
`Strong` regression must not call Rust `canonicalize_dtype`.

## Coercion and canonicalization sequence

The first coherent implementation step for a provider-backed Rust frontend is:

1. Retain the source origin in `DTypeLike` (or the existing array/extended
   metadata) and resolve a lazy `SupportsDType` provider exactly once.
2. Apply the source-specific `jax_dtype` class/default/extended branches, or
   call the provider's dtype constructor with `align` and `copy` for all other
   inputs.
3. For JAX `dtype`/user-dtype paths only, validate the resolved descriptor
   against the provider's supported JAX catalog and then apply the explicit-x64
   policy where the source calls `_maybe_canonicalize_explicit_dtype`.
4. Convert the resulting builtin or extended metadata to the existing
   `DtypeResult`; retain `DtypeResult::Extended` without display-name-only
   equality.

The future user-dtype entry point should be source-shaped, using existing
types rather than inventing a new enum, for example:

```rust
pub fn check_and_canonicalize_user_dtype(
    config: &DtypeConfig,
    dtype: &DTypeLike,
    fun_name: Option<&str>,
    allow_non_jax_dtypes: bool,
) -> Result<DtypeResult, DtypeError>
```

That signature is a contract target, not an authorization to implement the
full coercer in this slice. `allow_non_jax_dtypes=true` requires a wider
provider dtype descriptor than the closed `DType` enum for object, structured,
or non-native-endian NumPy dtypes. `canonicalize_dtype` may preserve such a
provider descriptor before a later JAX-validity check rejects it; Rust must not
pretend those descriptors are native catalog entries.

The corresponding provider-backed `jax_dtype` adapter should expose the
source options explicitly while retaining the same origin values:

```rust
pub fn jax_dtype(
    config: &DtypeConfig,
    obj: Option<&DTypeLike>,
    align: bool, // source default: false
    copy: bool,  // source default: false
) -> Result<DtypeResult, DtypeError>
```

`align` and `copy` are forwarded only to the provider constructor after the
`None`/builtin/extended branches. Their Rust default encoding and provider
descriptor type remain an API-integration decision; this signature is a
coercion contract, not a request to add the adapter now.

### Exact source profiles

`jax_dtype(obj, align=False, copy=False)`:

* `None` uses the config-dependent default float dtype.
* An extended dtype is returned unchanged; `align` and `copy` are not applied
  to that early-return branch.
* Builtin classes use `_DEFAULT_TYPEMAP` and then the provider constructor.
* Every other object, including strings and already-created NumPy dtype
  objects, is passed to `np.dtype(obj, align=align, copy=copy)`. Provider
  success and provider errors are preserved. Rust currently has no `align` or
  `copy` parameters; adding typed options belongs to the provider-backed
  frontend contract, not this metadata fix.

`canonicalize_dtype(x, allow_extended_dtype=False)`:

* Extended input with `allow_extended_dtype=false` raises the source internal
  `ValueError` (`canonicalize_dtype called on extended dtype ...`).
* Otherwise it calls `np.dtype(x)`; a provider `TypeError` is wrapped as
  `TypeError("dtype {x!r} not understood")`.
* With x64 disabled it narrows only the source 64-bit map
  (`int64/uint64/float64/complex128` to their 32-bit counterparts).
* This pure metadata helper is distinct from the full source coercer and does
  not validate every raw provider descriptor as a JAX array dtype.

`dtype(x)` and `check_and_canonicalize_user_dtype(...)` perform the source
validity checks after origin handling. Unsupported descriptors use the source
messages (`Value '{x}' with dtype {dt} is not a valid JAX array type...` or
`JAX only supports number, bool, and string dtypes, got dtype {dtype}`), with
the optional `in {fun_name}` suffix for user-dtype validation. Provider getter
failures must chain their original error; the existing Rust
`DTypeLikeError::Provider`/`source()` behavior is the intended seam.

## Explicit-x64 policy boundary

`_maybe_canonicalize_explicit_dtype` is used by source `dtype` and
`check_and_canonicalize_user_dtype`, not by `jax_dtype`'s explicit dtype
object path. When x64 is disabled:

* `Allow` returns the requested 64-bit dtype;
* `Error` raises the explicit-dtype `ValueError` and retains `fun_name`;
* `Warn` emits a `UserWarning` at source stack level 4 and returns the
  truncated dtype;
* x64 enabled returns the requested dtype without warning.

The existing Rust `canonicalize_explicit_dtype_with_name` and shared warning
provider represent this policy for the legacy lattice/user-dtype paths. Do not
route `jax_dtype(Some(DTypeInput::Strong(...)))` through that policy.

## Promotion and weak-type boundary

`_dtype_and_weaktype(value)` is exactly `dtype(value)` plus the weak predicate:
the value is weak when it is one of the builtin weak classes (`int`, `float`,
`complex`) or its provider/array reports weak typing. `lattice_result_type`
then preserves single-input and identical-dtype trivial paths, handles the
all-weak standard-promotion special case, or calls the LUB helper. `result_type`
replaces `None` with the default float dtype and converts a weak result back to
the configured default width.

Rust's `DTypeInput::Weak` is a legitimate lattice node, but it is not proof
that an earlier `jax_dtype` input was a Python class rather than a scalar
value. The frontend must classify origin before constructing the lattice node.
Do not broaden the existing five rounds of lattice/safe-cast behavior in this
contract.

## Cache contract and active remainder

The source private `_canonicalize_dtype` uses `functools.cache`. A Rust
replacement, when approved, must key the raw input before coercion and include
all semantic inputs: x64 enabled, `allow_extended_dtype`, and the raw dtype
origin/descriptor identity. It must not key only the post-coercion `DType`.
Successful results may be cached; exceptions are not cached. Unhashable raw
inputs must retain provider/source behavior rather than being silently string
normalized.

`_least_upper_bound` uses Python stdlib `functools.lru_cache(512)`. The Rust
mapping is a private bounded LRU with the same capacity; its key retains
promotion mode, x64 state, provider/catalog availability, and the ordered
lattice node vector including duplicates. Successful values are cached and
errors are not. The `weak_value_interner` in `jax/jax/_src/util.py:343` is a
native/C++ identity interner and is not a metadata cache to rewrite.

`SCALARCANONCACHE`: ready for a later, small Rust mechanism only after the
coordinator rules on key identity and eviction. Its key must keep scalar class
and scalar value origins separate and include x64/policy inputs; no cache is
implemented by this contract or by the known `jax_dtype` fix.

## Provider and API limits

The provider/native boundary supplies NumPy and `ml_dtypes` dtype metadata,
scalar-class resolution, exact string/alias parsing, structured/object dtype
descriptors, `align`/`copy` construction, and provider error text. Rust must
not add a Python runtime or oracle, and must not broaden `DType::parse` into a
case-insensitive substitute for NumPy's accepted aliases. The closed `DType`
catalog remains appropriate for native JAX promotion metadata; it is not a
universal representation of every raw NumPy dtype.

