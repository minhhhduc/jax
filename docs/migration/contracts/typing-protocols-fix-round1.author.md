# Typing protocol fix round 1

Status: bounded source-faithful correction for the pinned JAX 0.12.1 checkout
(`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`), 2026-12-11. This round owns
`src/_src/typing.rs` and `tests/typing_test.rs` only, plus this evidence note.
It does not change native code, `basearray`, core contracts, graph/index data,
or translation status.

## Corrections

- `DeprecatedArg` now owns an `Arc` identity marker. `new()` and `default()`
  allocate fresh source-equivalent instances, `Clone` retains alias identity,
  and `Eq`/`Hash` use that identity. `Debug`, `Display`, and `repr()` remain
  exactly `Deprecated`.
- `DLDeviceType` exposes the pinned source member paths
  `kDLCPU`, `kDLCUDA`, `kDLCUDAHost`, `kDLROCM`, `kDLROCMHost`, `kDLTPUHost`,
  and `kDLOneAPI`, with discriminants 1, 2, 3, 10, 11, 20, and 14. The
  source-shaped enum-value error retains the original `BigInt` value and
  displays `<value> is not a valid DLDeviceType`; no narrowing or truncation
  occurs. `TryFrom<i32>` is only a compatibility adapter over the shared
  `TryFrom<BigInt>` path.
- `jax::_src::typing::DType` and `ExtendedDType` are public re-exports of the
  existing dtype metadata types; no duplicate dtype catalog or dynamic `Any`
  runtime was introduced.
- `SupportsShape` is covered by both computed `Cow::Owned` and borrowed
  `Cow::Borrowed` fixtures. Shape getter failures preserve a nested source
  error. Provider construction remains lazy (zero getter calls before the
  explicit resolution, one call afterward), retains `Arc` identity, and
  preserves its error source chain.

## Verification

Focused `cargo test --test typing_test`: 5 passed, including positive and
negative 200-bit unknown device codes. `cargo fmt --all -- --check`,
`cargo test`, and `cargo clippy --lib --tests -- -D warnings` also pass. This
note must not be read as claiming the remaining runtime checker, native/provider owner,
`ArrayLike`, basearray, or core `ShapedArray` work is complete. The typing
file therefore remains active for those source descendants.
