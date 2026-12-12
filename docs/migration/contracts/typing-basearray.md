# Typing and base-array contract

Status: bounded contract with the first metadata/protocol chunk implemented
for the pinned JAX 0.12.1 checkout; native/basearray work remains active.

Source revision: `f89b64d60e936e8612f15d8d5dd0c0003d5007fb`.
The mappings are:

- `jax/jax/_src/typing.py` -> `src/_src/typing.rs` (117 source lines).
- `jax/jax/_src/basearray.py` and `basearray.pyi` -> one merged
  `src/_src/basearray.rs`, as required by the Rust source-layout rules.
- The native `jaxlib`/XLA array implementation remains native. The Python
  `Array = use_cpp_class(xc.Array)(Array)` replacement at
  `basearray.py:186-187` is not permission to create a fake Rust array store.

## Source facts

`typing.py:35-39` re-exports `ArrayLike`, `Array`, and `StaticScalar` from
`basearray`; `DType` is `np.dtype` (`42`), and `ExtendedDType` is currently
`Any` (`44-45`). The protocols are:

- `SupportsDType.dtype -> DType` (`48-51`), runtime-checkable in Python;
- `SupportsShape.shape -> tuple[int, ...]` (`53-55`);
- `SupportsSize.size -> int` (`57-59`);
- `SupportsNdim.ndim -> int` (`61-63`);
- `DuckTypedArray` requires `dtype` and `shape` (`84-88`).

`DTypeLike` (`65-76`) intentionally distinguishes a string name, scalar
class, NumPy dtype, and a dtype-bearing provider. It excludes `None`, object
dtypes, and structured dtypes. `DimSize`/`Shape` (`78-82`) allow integer or
future symbolic dimensions. `DeprecatedArg.__repr__` returns exactly
`"Deprecated"` (`99-103`); each source construction retains object identity,
while clones are aliases. `DLDeviceType` (`105-113`) mirrors DLPack with
these exact numeric values:

| Source member | Value |
| --- | ---: |
| `kDLCPU` | 1 |
| `kDLCUDA` | 2 |
| `kDLCUDAHost` | 3 |
| `kDLROCM` | 10 |
| `kDLROCMHost` | 11 |
| `kDLTPUHost` | 20 |
| `kDLOneAPI` | 14 |

`basearray.py:38-183` is a Python-side documentation/abstract surface whose
properties raise `NotImplementedError`. At `186`, `use_cpp_class` replaces it
with the native `xc.Array`. `StaticScalar` is the union of NumPy bool/number
and Python bool/int/float/complex (`190-196`), while `ArrayLike` is exactly
standard JAX `Array`, `np.ndarray`, or `StaticScalar` (`198-206`). The `.pyi`
surface adds static operator and NumPy-like method signatures, but it does not
define storage or a second array implementation.

The actual native boundary is visible in `jax/jax/_src/util.py:748-765`
(`use_cpp_class`) and `jax/jaxlib/xla_client.py:338-349` (`Array = _xla.Array`).
`jax/jaxlib/py_array.h:113-161` stores native dtype, shape, sharding, and
IFRT/PJRT-backed state; it is not a Python-free Rust value model. The C++
array and nanobind coupling therefore remain an explicit deferred boundary.

## Proposed Rust-shaped mapping

The first layer should reuse existing representations instead of introducing a
second dtype or dimension taxonomy:

| Python surface | Proposed Rust contract |
| --- | --- |
| `SupportsDType` | `pub trait SupportsDType { fn dtype(&self) -> Result<DType, TypingError>; }`, preserving a failing source property and its boxed error chain; provider-specific extension metadata remains `ExtendedDType`. |
| `SupportsShape` | `pub trait SupportsShape { fn shape(&self) -> Result<Cow<'_, [ShapeDim]>, TypingError>; }`, allowing a computed owned getter or a borrowed view. |
| `SupportsSize` | `pub trait SupportsSize { fn size(&self) -> Result<BigInt, TypingError>; }`, preserving Python's unbounded `int` rather than narrowing to `usize`. |
| `SupportsNdim` | `pub trait SupportsNdim { fn ndim(&self) -> Result<BigInt, TypingError>; }`, preserving the source `int` for arbitrary protocol implementations without inventing a non-negative/`usize` restriction. |
| `DuckTypedArray` | A trait bound over `SupportsDType + SupportsShape`; it does not own storage. |
| `DimSize` | `pub type DimSize = effects::ShapeDim`; integer dimensions use existing arbitrary-precision `BigInt`, while `ShapeDim::Symbolic(String)` is only the existing named-metadata adapter, not an arbitrary `DimExpr` identity. |
| `Shape` | An owned `Vec<ShapeDim>` at value boundaries, with `&[ShapeDim]` for protocol access; no parallel shape enum. |
| `DeprecatedArg` | An identity-bearing marker whose `Debug`/`Display` projection is exactly `Deprecated`; `new`/`default` create fresh identities and `Clone` preserves aliases. It is not `Option`, `Any`, or a sentinel integer. |
| `DLDeviceType` | `#[repr(i32)]` enum with the seven exact DLPack discriminants above and source member paths; `TryFrom<BigInt>` validates without narrowing and preserves unknown values in the source-shaped error. |

The existing `ClassToken` (`src/_src/custom_api_util.rs:69-105`) is the
identity carrier for scalar-class categories. A source scalar class and a
native/provider scalar class must retain their existing `ClassToken` identity;
this contract does not invent class IDs.

`DTypeLike` must retain input origin until dtype resolution, and a provider
must remain an object/lazy getter rather than an eagerly extracted enum value.
A concrete value shape is:

```text
DTypeLike =
    Name(String)                 # source string such as "float32"
  | ScalarClass(ClassToken)      # Python/NumPy scalar class identity
  | NumpyDType(DType)            # already-resolved NumPy dtype metadata
  | Provider(Arc<dyn SupportsDType>) # lazy provider object/getter
  | Extended(ExtendedDType)      # explicit current extended metadata seam
```

The first four variants must not be collapsed into `DTypeInput::Strong` until
the source-equivalent canonicalization/provider step. `ExtendedDType` reuses
the current owner identity and physical/tangent rules; it is not a generic
Python object escape hatch. Provider scalar-class IDs and provider dtype
resolution remain a provider contract, not a fabricated fallback. Provider
construction must not invoke `dtype`; the explicit resolution call invokes it
once and preserves a typed/source error chain.

`basearray` should re-export the canonical typing traits and aliases rather
than define a second global taxonomy. If a future `MainTypeShapeIndex` facade
is needed, it must be a re-export-only index over the actual
`SupportsDType`/`SupportsShape`/`SupportsSize`/`SupportsNdim` traits and
`DimSize`/`Shape` aliases. It must not become an enum of every array, dtype,
device, or tracer kind.

The existing symbolic `ShapeDim::Symbolic(String)` values are bounded named
metadata. Owner-backed symbolic dimension extensions remain pending the core
contract; these aliases do not claim that every source `DimExpr` is complete.

## Array-like and native boundary

The source-shaped `ArrayLike` mapping is conceptually:

```text
ArrayLike = StandardArray | HostTensor | StaticScalar
```

`StandardArray` is the future native-backed `xc.Array`/tracer adapter;
`HostTensor` is the future NumPy-compatible host provider; `StaticScalar`
contains Python scalar values plus provider scalar values. None of these is
implemented by this contract, and no placeholder `RustArray` or eager host
tensor is allowed. `ArrayLike` conversion must be introduced only after the
native/provider owner supplies concrete ownership, dtype, shape, and transfer
errors. The `.pyi` operator/method surface is consequently a later
`basearray.rs` layer, not part of the first protocol chunk.

Deferred native/provider work is explicit:

1. Bind or adapt the existing C++ `PyArray`/IFRT/PJRT storage without changing
   native code or routing through Python/nanobind.
2. Define the host-tensor provider and exact NumPy scalar catalog.
3. Define `ArrayLike` ownership/conversion errors and standard-array/tracer
   identity.
4. Integrate `core::ShapedArray` (`core.py:2405-2465`) and
   `canonicalize_shape` (`core.py:2076-2102`) without duplicating
   `ShapeDim`/dtype metadata.
5. Translate the `.pyi` operations only when the actual array owner and
   transformation semantics exist; a trait declaration alone is not behavior.

## First ready core-facing chunk

The immediately implementable, provider-independent chunk is the metadata
surface in `typing.rs`:

- `SupportsDType`, `SupportsShape`, `SupportsSize`, `SupportsNdim`, and
  `DuckTypedArray` traits;
- `DimSize`/`Shape` aliases over `effects::ShapeDim`;
- `DeprecatedArg` exact display/debug behavior;
- `DLDeviceType` with the seven pinned discriminants;
- origin-preserving `DTypeLike` metadata using existing `DType`,
  `ExtendedDType`, and `ClassToken`.

This chunk needs no native implementation, no provider singleton, and no
`ArrayLike` constructor. The coordinator-authorized `pub mod typing` export is
now present; no `basearray` export is implied. The first focused test file is
`tests/typing_test.rs` and cover:

- every `DLDeviceType` discriminant and rejection of an unknown code;
- `ShapeDim` BigInt and symbolic conversions, plus borrowed/owned shape views;
- protocol implementations for a small Rust metadata fixture;
- `DTypeLike` variant-origin preservation and `ClassToken` identity
  distinction;
- exact `DeprecatedArg` `Debug`/`Display` text;
- proof that no test constructs an array or invokes a native implementation;
  the provider test uses only an in-memory getter to verify lazy identity and
  error propagation.

No decorator macro is required for this chunk. The source
`@typing.runtime_checkable` (`typing.py:48`) maps only to a static Rust trait
bound plus an adapter: Python 3.12 structural `isinstance` does not validate
property return types/descriptors, so Rust traits do not claim full dynamic
runtime-checker equivalence. That runtime-checker node remains active pending
an object-capability bridge. `@use_cpp_class` (`util.py:748`) is a native
binding replacement hook, not a generic Rust attribute macro; its
source-specific map row records this language equivalence and leaves the
native boundary active.

## Remaining verification and ownership

The first chunk is implemented in `src/_src/typing.rs` with focused checks in
`tests/typing_test.rs`; `src/_src/mod.rs` exports only `typing`. `basearray.rs`
must wait for the native/provider contract and should not be marked complete
from protocol declarations alone. The provider, native array, host tensor,
`ArrayLike`, runtime structural checker, and `ShapedArray`/core integration
remain active dependencies.

This contract intentionally makes no platform choice and does not claim that
PJRT covers the Python `xc.Array` surface. It also does not claim whole-core
or whole-array readiness.
