# Generic-effect registry test correction review

Status: accepted - the P2 verification gap from the preceding review is
resolved at candidate `b73141bb9b70faf37a6b7e5e4174dbc8cf68da2e`.

## Scope and evidence

This review covers only the registry-test correction. The production blobs
`src/_src/core.rs`, `src/_src/effects.rs`, and
`src/macros/_src/core.rs` are byte-identical to `8c0119b`.

The former registry assertion was removed from
`tests/core_generic_effects_test.rs`, which now contains six tests. A separate
integration-test binary, `tests/core_generic_effects_registry_test.rs`,
contains exactly one test. Its first operations are the initial registry
length assertions, before any `Primitive::new`, `GenericEffect::new`, or
`ErrorEffect::new` call:

- `lowerable_effects`, `control_flow_allowed_effects`, and
  `custom_derivatives_allowed_effects` each have length 2;
- `remat_allowed_effects` has length 1; and
- `ordered_effects`, `shardable_ordered_effects`, and
  `partial_eval_kept_effects` each have length 0.

Only after those checks does the test construct a probe GenericEffect and
check membership in the three allowed registries and absence from remat and
the unrelated registries. It then constructs an ErrorEffect and checks the
expected ErrorEffect membership. Because this is a dedicated integration
binary, no other integration test can initialize or mutate these process-local
statics before the first-access assertions. A constructor-only registration
implementation would therefore fail at the first expected length of 2,
without relying on a test-only mutation or an implementation-specific hook.

The production definitions retain one static initial slice containing
ErrorEffect and GenericEffect for exactly the three allowed registries, and
the ErrorEffect-only initial slice for rematerialization.

## Verification

With `C:\tools\msys64\mingw64\bin;C:\tools\msys64` prefixed to `PATH`:

- `cargo fmt --all -- --check` passed;
- `cargo test --test core_generic_effects_test` passed: 6 tests;
- `cargo test --test core_generic_effects_registry_test` passed: 1 test;
- `cargo test --test core_primitive_test` passed: 6 tests;
- `cargo test --test effects_test` passed: 20 tests; and
- `cargo clippy --tests -- -D warnings` passed.

No production, Cargo, graph, or index files were changed. No Python execution
or graph/index mutation was performed. The candidate Rust index was not used
as fresh graph evidence; this correction is established by direct source and
isolated test inspection.
