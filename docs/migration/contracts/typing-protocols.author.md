# Typing protocol author evidence

Status: bounded implementation handoff for the first `typing.py` metadata
chunk, 2026-12-11. This document records source-specific mappings; it does
not claim `basearray.py`, native arrays, host tensors, or dynamic Python
protocol checking are implemented.

## Source-to-Rust mapping

| Pinned source | Rust evidence | Forms/status |
| --- | --- | --- |
| `jax/jax/_src/typing.py:48-51` `SupportsDType` | `src/_src/typing.rs:21-24` `SupportsDType::dtype` | Fallible `Result<DType, TypingError>` preserves a source property/provider error chain. No decorator macro. |
| `typing.py:53-63` `SupportsShape`, `SupportsSize`, `SupportsNdim` | `src/_src/typing.rs:27-43` | Shape supports `Cow` owned/borrowed values; size and ndim retain arbitrary `BigInt`; no narrowing or negative-value restriction. |
| `typing.py:84-88` `DuckTypedArray` | `src/_src/typing.rs:46-49` | Static Rust trait bound over dtype/shape protocols; no runtime structural-checker claim. |
| `typing.py:65-82` `DTypeLike`, `DimSize`, `Shape` | `src/_src/typing.rs:51-121` | Origin-preserving variants reuse `DType`, `ExtendedDType`, `ClassToken`, and `effects::ShapeDim`; provider is an `Arc` lazy getter. |
| `typing.py:99-103` `DeprecatedArg` | `src/_src/typing.rs:140-185` | Identity-bearing marker: fresh `new`/`default`, alias-preserving `Clone`, identity Eq/Hash, exact `Deprecated` repr/display/debug. |
| `typing.py:105-113` `DLDeviceType` | `src/_src/typing.rs:188-273` | Exact source member paths and seven discriminants; shared `TryFrom<BigInt>` validation preserves arbitrarily large unknown values, while `i32` delegates to it. |

## Decorator/native map lookup

| Python decorator/helper | Source evidence | Rust language-equivalent mapping | Macro status |
| --- | --- | --- | --- |
| `typing.runtime_checkable` | `jax/jax/_src/typing.py:48` | Static `Supports*` traits plus explicit adapters. Python 3.12 structural `isinstance` does not validate property return types/descriptors, so dynamic runtime equivalence remains active. | No function-like or attribute macro; no generic protocol macro invented. |
| `use_cpp_class` | `jax/jax/_src/util.py:748-765`; applied at `basearray.py:186` | Native binding replacement/adaptation only; Rust must preserve the C++ `xc.Array` owner rather than create storage. | No generic macro; native boundary remains active. |

The canonical decorator map has no reusable `runtime_checkable` or
`use_cpp_class` macro entry. Their source-specific non-macro mappings are
recorded here rather than presented as generic decorator support. Getter
functions are ordinary Rust methods; if future public getter helpers are
included, function and source-shaped bang forms must share one core under
R-10/R-11.

## Verification

`cargo test --test typing_test` passes 5/5. The checks cover lazy provider
construction (getter count remains zero), one explicit getter invocation,
provider identity through `Arc`, typed/source error chaining, owned shape
getters, arbitrary-precision size/ndim including a negative protocol value,
`DTypeLike` origin retention, exact `DeprecatedArg` text plus distinct
identity/hash behavior, all seven DLPack codes, and positive/negative
arbitrary-width unknown-code rejection. The tests do not construct an
array or call native code.

`src/_src/mod.rs` has the one authorized `pub mod typing` export. No
`basearray` export, native binding, host tensor, ArrayLike constructor,
provider singleton, or graph/index status change was made. The remaining
runtime checker, native/provider, ArrayLike, and core ShapedArray work stays
active and is covered by
`docs/migration/contracts/typing-basearray.md`.
