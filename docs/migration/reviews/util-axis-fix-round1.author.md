# Utility axis rank-evaluation fix

Status: P2 fix implemented, 2026-12-11.

## Finding resolved

The initial `canonicalize_axis_tuple` implementation eagerly called
`ndim.to_bigint()` before selecting the source branch. That changed observable
protocol order for scalar and sequence inputs: an axis/index or sequence getter
failure could be masked by a rank getter, and empty sequences incorrectly
probed rank.

The implementation now converts rank immediately only for `AxisInput::None`,
where `range(ndim)` requires it. Scalar and sequence branches pass the
original rank object into `canonicalize_axis`; that function performs
`IndexProtocol::source_index()` first and then probes rank. Sequence items are
visited in source order, canonicalized completely, and only then duplicate
checked. Therefore an empty sequence performs no rank conversion, a first
getter/index failure performs no rank conversion, and a later index failure
retains the rank-probe count from earlier successful items.

## Regression coverage

`tests/util_test.rs` adds a stateful `PyIndex` rank and fallible sequence cases
covering empty sequence, first getter, first index, second index after one
successful item, and scalar protocol failure. Tests assert source class/message,
event order, and exact rank getter counts. Existing bool, BigInt, negative/huge
rank, duplicate, macro, and sequence-helper coverage remains unchanged.

## Verification

- `cargo test --test util_test`: 20 passed.
- `cargo clippy --test util_test -- -D warnings`: passed.
- `cargo fmt --all -- --check`: passed.
- `cargo clippy --lib --tests -- -D warnings`: passed.
- Full `cargo test` passed after this ordering correction.

No production caller, native ABI, Cargo manifest, dependency, graph, or index
was changed. Array consumers and `moveaxis` remain active.

