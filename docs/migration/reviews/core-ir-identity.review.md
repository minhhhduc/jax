# Core IR identity/provider review

Status: superseded by the final round-2 re-review of fix commit `78ba7bf`;
the original findings and their final disposition are recorded in
`core-ir-identity-fix-round2.review.md`.

Reviewed files:

- `src/_src/core.rs`
- `tests/core_ir_test.rs`
- `src/macros/_src/core.rs`
- `docs/migration/contracts/core-ir.md`
- `docs/migration/contracts/core-ir-identity.author.md`

The upstream source was read directly at `jax/jax/_src/core.py`, especially
`Var`/`DropVar` (490-519) and `AbstractValue` (1781-1859). The Rust GitNexus
index was not refreshed: the primary Rust index does not contain this
worktree-only branch. No graph or index state was changed by this review.

## Findings

### P1 - `DropVar` loses its dynamic pretty-printer through `as_var`

- Rust: `src/_src/core.rs:327-332, 390-392`; regression assertion in
  `tests/core_ir_test.rs:53-61`.
- Source: `jax/jax/_src/core.py:502-504, 513-519`.
- Trigger: `let v = drop.as_var(); v.pretty_print(&context, true)` (or the
  `From<&DropVar> for Var` conversion).
- Impact: Python dispatches `DropVar.pretty_print` even through a
  base-typed `Var` reference and returns `_`. Rust converts the object to a
  plain `Var`; `Var::pretty_print` calls the naming context and returns `v0`
  (the focused test currently encodes this wrong result). Dead equation
  outputs can therefore acquire ordinary variable names in generated IR.
- Suggested fix: preserve the drop predicate in the shared pretty-print path
  by returning `_` when `Var::is_drop_var()` is true, or retain a dynamic
  wrapper instead of erasing the subtype override. Add the base-typed
  regression with the expected `_` result.

### P1 - Identity-preserving `AbstractValue` defaults depend on an
identity-breaking provider implementation

- Rust: `src/_src/core.rs:73-78, 104-129`; fixture implementation at
  `tests/core_ir_test.rs:13-16`.
- Source: `jax/jax/_src/core.py:1805-1815, 1820-1821`.
- Trigger: any provider implementing `clone_aval` as
  `Arc::new(self.clone())`, followed by `update_weak_type`,
  `update_manual_axis_type`, `strip_weak_type`, `normalize`, or `lo_ty`.
  The committed fixture does exactly this.
- Impact: source defaults return `self`; the Rust defaults return a fresh
  `Arc`, so pointer identity and provider interning/caching identity are lost
  even when no metadata changed. The comments require providers to preserve
  identity but the trait has no enforceable identity-preserving handle, and
  the focused tests do not assert `Arc::ptr_eq` for these defaults.
- Suggested fix: make the provider contract carry an existing shared aval
  handle (and require `clone_aval` to return that handle), rather than cloning
  the concrete value into a new `Arc`; add pointer-identity checks for every
  source self-default. Do not treat `Arc::new(self.clone())` as equivalent.

### P1 - `raise_val2` and `lower_val2` are incorrect aliases, not the
source flatten/unflatten protocol

- Rust: `src/_src/core.rs:211-217`.
- Source: `jax/jax/_src/core.py:1855-1859`, which calls
  `lo_vals_ft.unflatten()` and `ft.flatten(...)`.
- Trigger: a structured `FlatTree`/`lo_vals_ft` passed by callers such as
  source `xla_metadata`/`compute_on` output handling, or any provider whose
  `lower_val` returns multiple values requiring flatten metadata.
- Impact: the Rust signature accepts only `&[CoreIrValue]`, so it cannot
  unflatten the source tree; `raise_val2` forwards the flat slice directly.
  `lower_val2` returns a plain `Vec` and discards the `FlatTree` structure.
  This silently changes nested output reconstruction and multi-value aval
  behavior rather than leaving the missing provider explicit.
- Suggested fix: introduce the typed flatten-tree boundary and implement the
  source operations there, or return an explicit `UnsupportedProvider` until
  that provider exists. Do not delegate these methods to `raise_val`/
  `lower_val` with a plain vector.

### P1 - Required override errors lose the source `NotImplementedError` class and message

- Rust: `src/_src/core.rs:32-34, 46-50, 85-97, 123-126`.
- Source: `jax/jax/_src/core.py:1788-1792, 1817-1818`.
- Trigger: calling the base defaults `to_tangent_aval`, `to_ct_aval`, or
  `update`.
- Impact: JAX raises `NotImplementedError("must override")`. Rust exposes a
  generic `CoreIrError::NotImplemented { method }`, whose display is for
  example `to_tangent_aval: must override`; the method prefix and missing
  source error class are observable to callers and diagnostics.
- Suggested fix: retain a typed NotImplementedError-family result with the
  exact `must override` display (the method may remain structured metadata),
  and expose its source class separately from the text.

### P1 - `raise_val` changes the source `ValueError` arity boundary

- Rust: `src/_src/core.rs:137-146, 56-63`.
- Source: `jax/jax/_src/core.py:1826-1828`, where tuple unpacking raises the
  ordinary `ValueError` boundary for zero or multiple values.
- Trigger: `raise_val(&[])` or `raise_val` with more than one value.
- Impact: callers receive `CoreIrError::InvalidArity`, not a ValueError-family
  error, and its generic `raise_val expected 1 value, got N` text does not
  preserve Python's unpacking diagnostics. Code that classifies or catches
  ValueError therefore behaves differently.
- Suggested fix: use the project's typed ValueError adapter with the
  source-compatible zero/multiple-unpack diagnostics, or keep the operation
  behind an explicit provider error until that boundary is available.

### P1 - Naming and short-repr protocols cannot propagate source failures

- Rust: `src/_src/core.rs:149-156, 250-253, 327-332`.
- Source: `jax/jax/_src/core.py:502-504, 1830-1831`; the context lookup is a
  dictionary lookup and can raise `KeyError`, while `str_short` delegates to
  provider stringification.
- Trigger: a context without the `Var` key, or an aval/provider whose short
  string operation fails.
- Impact: `VarNameContext::var_name` and `AbstractValue::str_short` return
  infallible `String`, so Rust cannot preserve `KeyError` or provider errors.
  The default `str_short` also returns a Rust type-name suffix rather than the
  source `str(self)` result. `Var::pretty_print` and `Var` formatting thus
  either hide failures or emit non-source representations.
- Suggested fix: thread a typed `Result<String, SourceError>` (with a
  KeyError-family variant where applicable) through naming and short-repr
  APIs, and implement the default from the provider's source-compatible
  string representation. Do not silently substitute an empty/fallback name.

### P2 - `gensym` has no required function-like macro form

- Rust: `src/_src/core.rs:459-465`; no corresponding `gensym!` forward exists
  in `src/macros/_src/core.rs`.
- Source: `jax/jax/_src/core.py:507`, the public constructor-valued
  `gensym` API.
- Trigger: a Rust caller using the project-required `jax::gensym!()` form.
- Impact: the function exists, but the R-10 function/macro parity contract is
  incomplete for this translated API; macro-based code cannot compose the
  constructor through the standard façade.
- Suggested fix: add `gensym!()` as a single `$crate` forward to `gensym()` and
  re-export it from the macros module, with a test that function and macro
  forms produce the same constructor behavior.

### P1 - `set_aval` can deadlock while dropping the old provider

- Rust: `src/_src/core.rs:304-312`.
- Trigger: a public `AbstractValue` implementation whose `Drop` path calls
  back into `Var::aval`/`Var::set_aval` on the same variable. The assignment
  drops the old `Arc<dyn AbstractValue>` while the `RwLockWriteGuard` remains
  held; the callback then attempts to acquire the same non-reentrant lock.
- Impact: replacing an aval can hang indefinitely during provider teardown.
  This is reachable without unsafe code because the trait is public and
  provider destructors are arbitrary Rust code.
- Suggested fix: convert the new handle first, `mem::replace` it under the
  write lock, release the guard, and only then drop the returned old handle.
  Add a reentrant-drop regression with a bounded timeout or equivalent
  non-blocking assertion.

## Verification

- `cargo test --test core_ir_test` — 6 passed.
- `cargo test --test core_shape_test` — 23 passed.
- `cargo clippy --test core_ir_test -- -D warnings` — passed.
- `cargo clippy --test core_shape_test -- -D warnings` — passed.
- `cargo fmt --all -- --check` — passed.

These checks cover the committed tests and existing core-shape regressions;
they do not exercise the missing flatten-tree provider, source error classes,
base-typed `DropVar` pretty-print, fallible naming protocols, macro parity, or
reentrant provider destruction.
