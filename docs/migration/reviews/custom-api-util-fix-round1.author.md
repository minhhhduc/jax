# `custom_api_util` fix round 1 author report

Date: 2026-12-10  
Scope: four P1 findings from `custom-api-util-review.md`; no reviewer-file edits.

## Fixes

1. Repeated `#[register_custom_decorator_type]` applications now return the
   original type unchanged and submit duplicate descriptors that are
   deduplicated by the descriptor registry. The duplicate fixture now passes,
   matching Python's `_custom_wrapper_types.add(cls)` idempotence.
2. Registry identity is no longer the display name. The proc macro derives a
   source-span family key (`file:line:column`), which is shared by all generic
   monomorphizations of one declaration but differs for same-named declarations
   in separate modules/files. Human-readable names remain separate metadata.
3. `AttributeLookup` now has a provider-associated error type and a GAT output.
   Providers may return borrowed or computed/owned values. `forward_attr`
   transparently preserves provider type, display text, and source chain;
   non-`def*` names use a separate empty-message `NotForwarded` variant.
4. Direct function/bang registration takes an explicit `ClassToken`. It accepts
   unattributed native tokens through `ClassToken::native::<T>()` and source
   family tokens through `ClassToken::source(name, identity)`, returning the
   exact token unchanged without requiring a prior attribute-generated trait.

## Regression coverage

`tests/custom_api_util_test.rs` now covers:

- stored bound-value pointer identity;
- computed owned bound values;
- provider error type/display/source-chain preservation;
- bare non-forwarding error behavior;
- unattributed native/source token pass-through;
- generic-family registration and function-like evaluation once;
- duplicate attributes deduplicating to one descriptor;
- same-named declarations retaining distinct identities;
- `cfg_attr` and stacked attribute preservation;
- same-named declarations from separate crates;
- renamed dependency hygiene via the external fixture.

The duplicate fixture at
`.degraph/experiments/custom-api-util-duplicate` now compiles and runs; the
renamed fixture at `.degraph/experiments/custom-api-util-renamed` also passes.

## Verification

- `cargo fmt --all -- --check` - pass
- `cargo test --test custom_api_util_test` - 7 passed
- `cargo clippy --all-targets -- -D warnings` - pass
- `cargo test --all-targets` - pass
- `cargo run --quiet` from `.degraph/experiments/custom-api-util-renamed` - exit 0
- `cargo run --quiet` from `.degraph/experiments/custom-api-util-duplicate` - exit 0
- `cargo run --quiet --package custom-api-same-crates-consumer` from
  `.degraph/experiments/custom-api-util-same-crates` - exit 0

The implementation remains limited to registration/forwarding infrastructure;
custom JVP/VJP execution, tracing, AD, JIT, and native backend behavior remain
unimplemented and active.
