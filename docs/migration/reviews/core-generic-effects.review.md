# Core generic abstract-effects review

Review target: commit `8c0119b4641bf227dc535af2ab9135af609f15f4`
(`feat: add bounded generic abstract effects`) in the `core-generic-effects`
candidate worktree. The comparison baseline is the corrected contract
`D:/work/projects/rust-jax/docs/migration/contracts/core-generic-effects.md`
and pinned JAX 0.12.1 commit
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`.

## Finding

### P2 - the first-access registry test constructs the effect too early

`tests/core_generic_effects_test.rs:174-185` names the test
`generic_effect_is_registered_before_constructing_an_effect`, but
`check_registry` constructs `GenericEffect::new(...)` at line 176 before it
calls `registry.contains` at line 177. A regression that registered
`GenericEffect` only as a construction side effect would therefore still pass
this test. The same test also does not assert the initial size of the three
allowed registries or that unrelated initial registries remain unchanged.

The production implementation does use a static `TypeId` slice for the three
allowed registries and keeps rematerialization on the ErrorEffect-only slice,
so this is a verification gap rather than an observed runtime defect.

Suggested test correction: force first access with `registry.len()` (and assert
the expected initial count) before constructing any `GenericEffect`, then
construct a probe and check membership. Check all three allowed registries and
the rematerialization registry independently; if global test state makes exact
counts unsuitable, use a fresh isolated `EffectTypeSet` fixture with the same
static initial slice or a dedicated first-access test process.

## Accepted bounded behavior

Subject to the test-gap correction above, no other actionable implementation
findings remain in this slice:

- `GenericEffect` has one private immutable primitive handle. `PartialEq`,
  `Eq`, `Hash`, `Effect::value_eq`, and `Effect::value_hash` use Primitive
  allocation identity, not the mutable name or metadata. Cloned Primitive
  handles compare/deduplicate; fresh same-name handles remain distinct. Debug
  and display read the current primitive name after rename without changing
  the effect hash.
- `EffectValue` receives the existing class-sensitive type/value hash path,
  and `Effects` deduplicates same-identity GenericEffect values while keeping
  fresh same-name values separate. No second effect collection or Primitive
  registry was introduced.
- `ERROR_AND_GENERIC_EFFECT_TYPES` is a static initial slice used by exactly
  `lowerable_effects`, `control_flow_allowed_effects`, and
  `custom_derivatives_allowed_effects`; `remat_allowed_effects` remains
  ErrorEffect-only. Registration is type-level and independent of constructing
  a Primitive or GenericEffect in production code.
- `_effect_free_abstract_eval` and `_generic_effectful_abstract_eval` are lazy
  `FnMut` wrappers. Construction does not invoke the callback; each invocation
  calls it once with the original payload and insertion-ordered `JaxprParams`.
  Output and error values propagate unchanged. The effect-free wrapper returns
  the canonical `&'static effects::no_effects` only after success; the generic
  wrapper allocates exactly one owned GenericEffect only after success.
- Callback errors short-circuit before effect construction, and the generic
  wrapper does not call or translate a failed callback a second time.
- Function-like macros are one-expression `$crate` forwards to the same
  helper functions. The focused macro test exercises both forms; no separate
  macro logic or evaluation path is present.
- The author contract correctly leaves Primitive callback storage,
  `def_abstract_eval*` registration methods, bind/trace/evaluator behavior,
  arrays, and native execution active. The dataclass decorator remains
  unmapped and the GenericEffect class/decorator subtree must not be marked
  complete from this explicit struct.

## Source and caller evidence

The pinned source was read directly at `jax/jax/_src/core.py:690-744` and
`jax/jax/_src/effects.py:61-149`. It confirms that the two wrappers return the
original callback result, attach no effect on failure, return `no_effects` for
the effect-free path, and attach one `GenericEffect(self)` only after success.
The three source registrations are lowerable, control-flow-allowed, and
custom-derivative-allowed; rematerialization is not a GenericEffect registry.

The upstream GitNexus index was queried with explicit repository `jax` and the
project-local `.gitnexus` store. It is pinned to the baseline revision (1,816
files, 65,337 nodes, 170,934 edges); the retained source confirms the
Primitive registration methods as the future callback-storage crossings. The
candidate's Rust index is not current for this commit, so no Rust graph
coverage or caller-completion claim is made.

## Verification

- `cargo fmt --all -- --check`: passed.
- `cargo test --test core_generic_effects_test`: 7 passed.
- `cargo test --test core_primitive_test`: 6 passed.
- `cargo test --test effects_test`: 20 passed.
- Combined `cargo clippy --test core_generic_effects_test --test
  core_primitive_test --test effects_test -- -D warnings`: passed.
- No Python was executed. This review changed only this review document; no
  production source, Cargo, graph/index, commit, merge, or push mutation was
  performed.

## Residual limits

The static registry test needs the first-access correction before it can serve
as evidence for the contract's construction-independence requirement. Full
Primitive callback ABI/storage, registration callers, tracing, abstract-value
execution, dataclass translation, and native/backend behavior remain outside
this bounded slice.
