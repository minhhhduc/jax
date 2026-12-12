# `custom_api_util` source-fidelity review

Review date: 2026-12-10  
Baseline: JAX 0.12.1, `jax-v0.12.1`, commit `f89b64d60e936e8612f15d8d5dd0c0003d5007fb`  
Scope: `jax/jax/_src/custom_api_util.py` (857 bytes), its four source consumers
(`custom_jvp`, `custom_vjp`, `custom_vmap`, and `custom_partitioning`), and the
Rust utility/macro/test/fixture files listed in the assignment.

## Findings

### P1 - repeated registration attributes do not preserve the source decorator's idempotence

- **Location:** `jax-macros/src/lib.rs:52-63`; `.degraph/experiments/custom-api-util-duplicate/src/main.rs:1-3`.
- **Trigger:** apply the equivalent decorator twice, as Python permits:
  `@register_custom_decorator_type` above another identical application on one
  class. The source function does `set.add(cls)` and returns `cls`; adding the
  same class twice is harmless and both applications return the original class.
- **Observed impact:** the Rust attribute emits a `CustomDecoratorTypeClass`
  implementation on each application. The duplicate fixture fails with
  `E0119: conflicting implementations`, so valid source usage becomes a
  compile-time failure. The contract currently describes this failure as the
  expected result (contract lines 188-192), which encodes the wrong meaning.
- **Minimal fix:** make the generated registration implementation/family token
  safe for repeated application, or have the attribute detect an already
  registered expansion and emit only the original item/one implementation.
  Add a passing stacked-attribute fixture; retain the duplicate fixture only as
  a regression against accidental duplicate impl generation, not as a claimed
  source-equivalence result.

### P1 - registration identity is the display name, so distinct class families collide

- **Location:** `src/_src/custom_api_util.rs:19-23,39-60,68-76`; `jax-macros/src/lib.rs:49-63`.
- **Trigger:** define two independently declared types with the same identifier
  in different modules (or in separate crates) and mark both with the
  attribute. Also compare two generic instantiations of one family. The latter
  must deduplicate; the former must not.
- **Observed impact:** the macro emits `NAME = ident.to_string()` and an
  inventory entry containing only that string. `BTreeSet<&str>` then merges
  distinct `SameName` classes. The source `_custom_wrapper_types` is a set of
  class objects, so equality is object/class identity, not `__name__`. This
  loses registrations for custom wrapper classes and can make later class-family
  checks select the wrong type. The current `GenericWrapper` test proves only
  the desired generic-family deduplication and cannot detect same-name
  collisions.
- **Minimal fix:** split a human-readable `NAME` from a generated, per-type
  family identity. The attribute should emit a unique family marker/key for
  each declaration, while the marker remains shared by all monomorphizations of
  that declaration. Use that identity in inventory/runtime sets; do not use
  `TypeId<T>` directly because it would incorrectly distinguish generic
  instantiations. Add modules/crate and generic-family fixtures.

### P1 - `forward_attr` erases provider exception type, message, and source

- **Location:** `src/_src/custom_api_util.rs:93-106,109-157,165-177`.
- **Trigger:** a wrapped callable has a `def*` attribute provider that raises a
  non-lookup exception (for example, a property/descriptor raises a typed
  `ValueError` with a source message), or a missing attribute whose provider
  has a source-specific `AttributeError` message.
- **Observed impact:** Python calls `getattr(self_.fun, name)` and propagates
  whatever exception the provider raises. Rust forces every provider through
  `Result<_, AttributeLookupError>` and `AttributeLookupError::new` formats a
  new generic message (`attribute \`...\` is not available`). The provider's
  concrete error class, message, and source chain cannot survive this API.
  The test covers only a borrowed value and a synthesized `defmissing` error,
  so it cannot establish propagation fidelity.
- **Minimal fix:** give `AttributeLookup` an associated provider error type and
  return it transparently (or wrap it in an error enum whose `source()` retains
  the original error). Keep the separate non-forward branch as a bare
  `AttributeError` equivalent with an empty message. Add tests for a provider
  error with a distinct type/message/source and for the empty-message
  non-`def` path, checking category as well as `Display`.

### P1 - the direct registration function rejects valid source-shaped class tokens

- **Location:** `src/_src/custom_api_util.rs:63-76`; `tests/custom_api_util_test.rs:131-180`.
- **Trigger:** call the function form with an unattributed Rust class-like
  token or a native Rust type, e.g. `register_custom_decorator_type(Plain)`.
  The source helper has no runtime validation: its argument is the class object,
  it adds that object to the set, and returns that exact object unchanged.
- **Observed impact:** Rust requires `T: CustomDecoratorTypeClass`, so an
  otherwise valid token does not compile unless a marker implementation is
  manually supplied. The test only registers values of manually marked types
  (`GenericWrapper` and `AttributeRegistered`), and therefore treats an
  instance as a class token without establishing that contract. This narrows
  function and bang API availability and makes native/unattributed class
  objects impossible to pass through unchanged.
- **Minimal fix:** define an explicit class-token contract separate from the
  optional family-registration metadata. The pass-through function/macro must
  accept and return an exact token for unattributed/native types; only marked
  tokens should contribute a family identity. Add compile tests for an
  unattributed token, a marked class token, and a non-class value, documenting
  the intended distinction rather than inferring it from a generic instance.

## Verified behavior and path coverage

- `src/_src/custom_api_util.rs` supplies the function core and explicit lookup
  traits; `src/macros/_src/custom_api_util.rs:6-11` forwards the bang form to
  that core; `jax-macros/src/lib.rs:23-66` supplies the attribute form. The
  approved namespace split is present: root function/attribute path and the
  parallel `jax::macros::_src::custom_api_util::register_custom_decorator_type!`
  path. No fake JIT/custom-JVP/VJP implementation was introduced.
- The renamed-dependency fixture passes:
  `cargo run --quiet --manifest-path .degraph/experiments/custom-api-util-renamed/Cargo.toml`.
  This verifies proc-macro crate hygiene for both the attribute and bang forms.
- The duplicate fixture reproduces the documented `E0119`, but that result is
  the P1 source-fidelity failure above, not a passing semantic check.
- Focused Rust test: `cargo test --test custom_api_util_test` - 6 passed.
- Workspace checks: `cargo fmt --all -- --check` - passed;
  `cargo clippy --workspace --all-targets -- -D warnings` - passed;
  `cargo test --workspace` - 122 passed, 0 failed.
  These results demonstrate current tests/build hygiene only; they do not
  disprove the source counterexamples because the current tests omit them.

## Graph/source evidence and residual scope

The connected MCP GitNexus registry does not expose either `rust-jax` or
`jax`, so no MCP GitNexus context query was used as evidence (both returned
"Repository not found"). The local Rust guard receipt records a separate
`rust-jax` index with 61 files/1,062 nodes and unchanged upstream hashes, but
that receipt is not a live MCP connection. The connected depgraph store does
expose graph `jax` from `D:/work/projects/rust-jax/jax`; its queried nodes place
`register_custom_decorator_type` at source lines 18-20 and `forward_attr` at
22-26, with incoming `forward_attr` edges from all four consumer classes and a
registration edge to `_custom_wrapper_types`. This supports the source and
consumer mapping but is not evidence that the Rust graph is available.

The canonical decorator map correctly leaves `custom_jvp` and `custom_vjp`
unmapped; this review does not treat the utility's passing tests as coverage of
their transformation, tracing, AD, or native-backend behavior. The existing
`cfg_attr` use gates an unrelated derive, not registration, while renamed-crate
compilation is covered by the narrow fixture. Stacked-order and cfg-gated
registration need the new counterexample tests above before this slice can
claim full macro-form parity.

## Round 1 re-review (Luna)

Review date: 2026-12-10  
Scope: current implementation after the four P1 fixes, current focused tests,
renamed/duplicate/same-crates fixtures, and the isolated additional fixture
under `.degraph/experiments/custom-api-review/`. No product source, product
Cargo manifest, graph, or index was changed.

This section supersedes the pre-fix observations earlier in this report; those
observations remain as the original review record.

### Prior-finding verdicts

1. **Repeated registration attributes: addressed for the tested macro forms.**
   The proc macro now emits only inventory descriptors, so normal stacked
   attributes no longer produce duplicate trait implementations. The original
   duplicate fixture exits 0 and its registry count is one. An additional
   stacked fixture using the root path, an imported attribute alias, and an
   active `cfg_attr` also exits 0; a disabled `cfg_attr` registration exits 0
   with no descriptor. This matches the source `set.add(cls)` idempotence for
   these forms.
2. **Macro-generated same-name family identity: addressed in the proven macro
   cases, but not for native class tokens.** The source-span key separates the
   two same-named modules and the two helper crates; the focused test and
   `custom-api-util-same-crates` fixture both pass. The native-token path still
   fails the source class-identity contract; see the new P1 below.
3. **Provider error and forwarding behavior: addressed for the tested
   protocol.** The associated error type and GAT preserve a provider's
   concrete error, display text, source chain, and computed owned values. The
   non-`def*` branch is a separate empty-display/no-source variant. Focused
   tests cover all of these and pass.
4. **Direct class-token acceptance: pass-through API addressed, identity not
   fully addressed.** `ClassToken::native::<T>()` and `ClassToken::source(...)`
   return unchanged tokens without an attribute-generated trait. However,
   `native::<T>` still uses `type_name::<T>()` for both display and identity,
   so distinct native types with the same Rust library/type path collapse.

### New findings

#### P1 - `ClassToken::native` still collapses distinct native classes with the same Rust type name

- **Location:** `src/_src/custom_api_util.rs:65-73`.
- **Trigger:** two versions of the same package/library name (`same-native-lib`
  0.1.0 and 0.2.0), each defining `NativeClass`, are imported under aliases.
  `TypeId::<v1::NativeClass>() != TypeId::<v2::NativeClass>()`, but both
  `type_name::<T>()` strings are `same_native_lib::NativeClass`. Register
  `ClassToken::native::<V1>()` and `ClassToken::native::<V2>()`.
- **Observed impact:** the isolated fixture
  `.degraph/experiments/custom-api-review/src/main.rs:4-18` reported
  `native identity collision: expected 2, got 1` and exited 1. This is the
  same source-level error as using a display name as class identity: two
  distinct class objects/types are merged in the registry.
- **Minimal fix:** represent native identity with a type-identity key such as
  `TypeId` (or another per-concrete-type opaque key), while retaining
  `type_name::<T>()` only as display metadata. Keep `ClassToken::source` for
  source generic families, where all monomorphizations intentionally share one
  family key. Add the two-version fixture as a failing regression until fixed.

#### P2 - descriptor equality/ordering includes display metadata despite identity being the class key

- **Location:** `src/_src/custom_api_util.rs:21-25,83-100`; `ClassToken::source`
  at lines 57-63.
- **Trigger:** register `ClassToken::source("A", "same-id")` and
  `ClassToken::source("B", "same-id")`. The descriptor documentation says
  `identity` is the class-family key and `display_name` is human-readable
  metadata, but the derived `Eq`/`Ord` compare both fields.
- **Observed impact:** the same isolated fixture at lines 20-28 reported
  `descriptor identity includes display metadata: expected 1, got 2` and
  exited 1. A metadata-only change creates a second registration for the same
  family key, so registry deduplication is not actually identity-based.
- **Minimal fix:** make registry equality/order key on identity alone and keep
  display metadata outside that key (for example, identity-keyed storage with a
  defined first-wins/metadata-update policy). Add a focused same-identity,
  different-display test.

No source-span remapping collision is reported: the current same-module,
same-crate, and separate-crate fixtures prove distinct keys in their tested
locations, and no remapped-path collision was reproduced.

### Re-review commands and results

- `cargo test --test custom_api_util_test`: 7 passed, exit 0.
- `cargo fmt --all -- --check`: exit 0.
- `cargo clippy --workspace --all-targets -- -D warnings`: exit 0.
- `cargo test --workspace`: all workspace test binaries passed (135 tests by
  harness count), exit 0. No Python tests or Python runtime were invoked.
- `.degraph/experiments/custom-api-util-duplicate`:
  `cargo run --quiet --manifest-path ...`: exit 0.
- `.degraph/experiments/custom-api-util-renamed`:
  `cargo run --quiet --manifest-path ...`: exit 0.
- `.degraph/experiments/custom-api-util-same-crates/consumer`:
  `cargo run --quiet --manifest-path ...`: exit 0.
- `.degraph/experiments/custom-api-review --bin stacked`: exit 0; normal,
  alias, and active `cfg_attr` stacked registrations deduplicate. The command
  emits only an unused-struct warning.
- `.degraph/experiments/custom-api-review --bin cfg_disabled`: exit 0; a false
  `cfg_attr` emits no registration. The command emits only an unused-struct
  warning.
- `.degraph/experiments/custom-api-review --bin custom-api-review-consumer`:
  exit 1 by design, reproducing both new identity failures above. It prints
  the two expected-vs-observed count mismatches before exiting.

## Round 2 re-review (Luna)

Review date: 2026-12-11  
Scope: the two remaining round-1 identity findings after the round-2 fix;
current source, tests, and isolated fixtures only. No product source, Cargo
manifest, graph, or index was changed. The four earlier P1 verdicts remain
unchanged: duplicate attributes, tested macro-family identity, provider/GAT
error forwarding, and explicit class-token pass-through remain addressed.

### Verdicts on the remaining findings

1. **Native class identity: addressed.** `ClassToken::native<T>()` now retains
   `type_name::<T>()` only as display metadata and stores
   `ClassIdentity::Native(TypeId::of::<T>())` (`src/_src/custom_api_util.rs:87-99`).
   The two-version fixture uses package versions 0.1.0 and 0.2.0 with the same
   Rust library/type path, first asserts their `TypeId`s differ, registers both,
   and now exits 0. This directly closes the prior `type_name` collision.
2. **Display metadata in registry identity: addressed.**
   `CustomDecoratorTypeDescriptor` now compares by `ClassIdentity` only
   (`src/_src/custom_api_util.rs:29-47`), and the HashMap registry applies the
   documented first-wins policy (`src/_src/custom_api_util.rs:110-158`). The
   focused regression registers `("first-display", "shared-family-round2")`
   and `("second-display", "shared-family-round2")`, observes one descriptor,
   and verifies the first display name. The isolated fixture's same-identity
   metadata case also exits 0.

### Fresh counterexample and regression results

- `.degraph/experiments/custom-api-review --bin custom-api-review-consumer`:
  exit 0. This is the formerly failing two-version native-type and
  same-identity/different-display counterexample fixture; both checks pass.
- `.degraph/experiments/custom-api-review --bin stacked`: exit 0.
- `.degraph/experiments/custom-api-review --bin cfg_disabled`: exit 0.
- `.degraph/experiments/custom-api-util-duplicate`: exit 0.
- `.degraph/experiments/custom-api-util-renamed`: exit 0.
- `.degraph/experiments/custom-api-util-same-crates/consumer`: exit 0.
- `cargo test --test custom_api_util_test`: 8 passed, exit 0.
- `cargo fmt --all -- --check`: exit 0.
- `cargo clippy --workspace --all-targets -- -D warnings`: exit 0.
- `cargo test --workspace --all-targets --quiet`: exit 0; every Rust test
  harness passed and no Python tests/runtime were invoked.

No new breakage was reproduced from the typed identity or first-wins changes.
The source-span macro identity remains accepted within the tested same-module,
same-crate, and separate-crate scope; this review does not broaden that claim
to untested remapped-path scenarios.
