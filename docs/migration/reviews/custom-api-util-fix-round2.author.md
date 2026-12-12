# `custom_api_util` fix round 2 author report

Date: 2026-12-11  
Scope: the two P1 findings in the round-1 re-review; the reviewer file was not
edited.

## Fixes

1. `ClassToken::native::<T>()` now keeps `type_name::<T>()` only as display
   metadata and keys identity with `TypeId::of::<T>()`. Distinct concrete
   native types that share a display path therefore remain separate.
2. `CustomDecoratorTypeDescriptor` now stores a typed `ClassIdentity` and
   compares descriptors by identity only. Source-family keys remain the
   source-span keys emitted by the attribute macro, so generic
   monomorphizations retain one family. The identity-keyed registry uses a
   first-wins policy: static inventory entries precede runtime submissions,
   and the first runtime descriptor for an identity supplies its display name.

## Regression coverage

- Focused Rust tests cover same-identity source tokens with different display
  names; one descriptor remains and the first display name wins.
- `.degraph/experiments/custom-api-review --bin custom-api-review-consumer`
  covers two versioned native crates with the same display path and the
  metadata-only source-key case; it now exits 0.
- Existing duplicate, renamed-dependency, and same-named-separate-crate
  fixtures remain passing.

## Verification

- `cargo test --test custom_api_util_test` - 8 passed
- `cargo fmt --all -- --check` - exit 0
- `cargo clippy --workspace --all-targets -- -D warnings` - exit 0
- `cargo test --workspace --all-targets --quiet` - exit 0
- `cargo run --quiet --bin custom-api-review-consumer` from
  `.degraph/experiments/custom-api-review` - exit 0
- `cargo run --quiet` from `.degraph/experiments/custom-api-util-renamed` -
  exit 0
- `cargo run --quiet` from `.degraph/experiments/custom-api-util-duplicate` -
  exit 0
- `cargo run --quiet --package custom-api-same-crates-consumer` from
  `.degraph/experiments/custom-api-util-same-crates` - exit 0

The implementation remains limited to registration/forwarding infrastructure;
custom JVP/VJP execution, tracing, AD, JIT, and native backend behavior remain
unimplemented.
