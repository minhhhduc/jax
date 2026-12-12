# `custom_api_util` in-crate macro integration report

Date: 2026-12-11  
Scope: verify the actual library-crate procedural-attribute expansion path;
the existing reviewer report was not edited.

## Finding and fix

The external integration fixtures already exercised `FoundCrate::Name(...)`,
including a renamed dependency. An in-crate expansion instead selected
`FoundCrate::Itself`, whose generated `::jax` path was unresolved because the
library crate had no self alias. The new unit test in
`src/_src/custom_api_util.rs` reproduced that compiler error first, then
`src/lib.rs` added the minimal `extern crate self as jax;` alias.

The proc macro keeps the existing split: an in-crate consumer resolves
through `::jax`, while external and renamed consumers resolve through the
dependency name returned by `proc_macro_crate`. Registration still emits the
original item and submits the same descriptor to the shared inventory core.

## Regression coverage

`_src::custom_api_util::tests::in_crate_attribute_registration_uses_the_library_core`
annotates a real unit-test type with the crate's registration attribute,
constructs it, verifies its source-family descriptor, and exercises the same
function core used by the bang facade.

## Verification

- Before the alias: `cargo test --lib` reproduced `E0433` (`could not find
  `jax` in the list of imported crates`) from the in-crate attribute expansion.
- After the alias: `cargo test --lib` - 1 passed.
- `cargo fmt --all -- --check` - exit 0.
- `cargo clippy --workspace --all-targets -- -D warnings` - exit 0.
- `cargo test --workspace --all-targets --quiet` - exit 0.
- `cargo run --quiet --manifest-path
  .degraph/experiments/custom-api-util-renamed/Cargo.toml` - exit 0.
- Existing duplicate-registration, same-crates, and two-version
  native-identity fixtures remain in the verification matrix and passed in
  the preceding integration run.

No new dependencies or product behavior beyond proc-macro crate-path hygiene
were introduced.
