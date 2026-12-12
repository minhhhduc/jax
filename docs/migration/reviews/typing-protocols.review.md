# Typing protocols review

Status: bounded independent review of the first metadata/protocol chunk for
JAX 0.12.1 (`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`). The review covers
`src/_src/typing.rs`, `tests/typing_test.rs`, and the source-shaped
`jax/jax/_src/typing.py` contract. Native arrays, host tensors,
`ArrayLike`, dynamic `runtime_checkable`, actual symbolic `DimExpr`, and
basearray operations remain active and are not treated as missing work here.

## Findings

### P1 — `DeprecatedArg` collapses Python object identity into value equality

- Location: `src/_src/typing.rs:134-136` (`Clone, Copy, Default, Eq, Hash,
  PartialEq` on a zero-sized unit struct).
- Trigger: two independently created Rust markers compare equal and have the
  same hash (`let a = DeprecatedArg; let b = DeprecatedArg; assert_eq!(a,
  b)`). In the pinned source, `DeprecatedArg` overrides only `__repr__`;
  `DeprecatedArg()` and a second `DeprecatedArg()` are distinct Python
  objects (`a is not b`, identity equality/hash), even though both render as
  `Deprecated`.
- Consequence: identity checks and maps/sets that use the marker can merge
  separate source instances. The current text-only test passes while missing
  this observable semantic difference.
- Suggested fix: make construction produce an identity-bearing, non-`Copy`
  value and implement equality/hash from that identity, while retaining the
  exact `Debug`/`Display` text. Add a regression using two independent
  constructors and assert they are not equal and have distinct identity.

### P2 — Public `DLDeviceType` names do not preserve the source API

- Location: `src/_src/typing.rs:159-166` (`KdlCpu`, `KdlCuda`,
  `KdlCudaHost`, etc.) versus `jax/jax/_src/typing.py:106-113`
  (`kDLCPU`, `kDLCUDA`, `kDLCUDAHost`, `kDLROCM`, `kDLROCMHost`, `kDLTPUHost`,
  `kDLOneAPI`).
- Trigger: source-shaped Rust callers cannot write `DLDeviceType::kDLCPU` (or
  the other source member names); only the conventional Rust spellings
  compile. This rename is not forced by Rust—non-CamelCase enum variants or
  exact associated compatibility constants are available.
- Consequence: code translated from source and callers expecting the public
  enum member names fail to compile, contrary to the API-name preservation
  requirement.
- Suggested fix: expose the exact source names (variants or compatibility
  constants) and add compile-time/use-site tests for all seven names while
  retaining the exact numeric discriminants.

### P2 — DLPack conversion narrows the source's unbounded integer input

- Location: `src/_src/typing.rs:181-194` (`TryFrom<i32>`).
- Trigger: Python `IntEnum` construction accepts any Python `int` and rejects
  an unknown value; for example `DLDeviceType(1 << 100)` is an unknown-code
  error, not an input type limitation. The Rust conversion cannot be called
  with a `BigInt`/arbitrary-width integer, and a caller that narrows first can
  overflow or truncate before validation.
- Consequence: unknown-code validation is complete only for the bounded
  `i32` caller domain, not for the source contract. Valid seven codes remain
  representable, but oversized unknown codes have no source-equivalent safe
  entry point.
- Suggested fix: provide an arbitrary-width integer conversion (for example a
  `BigInt` path) that compares against the seven codes and rejects every
  other value without narrowing; retain `repr(i32)` for native discriminants.
  Test very large positive and negative unknown values.

### P2 — The `Cow` shape contract has no borrowed-view regression test

- Location: `src/_src/typing.rs:27-29` and `tests/typing_test.rs:50-53,
  125-147`.
- Trigger: the trait signature permits `Cow::Borrowed`, but the only fixture
  returns `Cow::Owned` and the focused test inspects that path. A future
  lifetime or ownership change could break borrowed protocol implementations
  without changing the current five-test result.
- Consequence: the documented owned/borrowed shape adaptation is only
  compile-time implied, not behaviorally covered at the protocol boundary.
- Suggested fix: add a fixture returning a borrowed slice and assert the
  borrowed branch (alongside the existing owned fixture) without introducing
  an array implementation.

## Verified behavior / deliberate remainder

- `cargo test --test typing_test`: **5 passed, 0 failed**.
- The focused tests do verify lazy provider construction (zero getter calls),
  one explicit getter call, `Arc` provider identity, propagated getter source
  errors, owned shape representation (the borrowed branch is a finding above),
  arbitrary-precision size and ndim including a negative protocol value, dtype-origin variants,
  `Deprecated` text, all seven numeric codes, and unknown `99` rejection.
- `SupportsDType`/shape/size/ndim and `DuckTypedArray` are honest static Rust
  protocol adaptations. The staged static boundary intentionally does not
  claim Python's dynamic `runtime_checkable` predicate. No function/macro gap
  is reported for future array operators or native/provider APIs outside this
  chunk.

## Evidence and residual gaps

- Source checked: `jax/jax/_src/typing.py` and the basearray import/native
  replacement lines at the pinned revision above.
- Rust GitNexus receipt reports 123 files, 2,344 nodes, and 4,847 edges, but
  predates the typing files; it was not refreshed for this review. Findings
  therefore rely on direct source/test inspection, not graph freshness.
- No Rust source, test, index, or persisted-state files were changed by this
  review; this file is the only owned output.

