# Effects translation review

This document is my independent review. The original report was overwritten by
the round-one author; the findings below are reconstructed from my prior review
record, then independently rechecked against the round-one source and tests.
The author's overwritten report is preserved verbatim in
`effects-fix-round1.md`; it is not treated as independent verification.

Review target: `src/_src/effects.rs` and `tests/effects_test.rs`, compared with
`jax/jax/_src/effects.py` at JAX 0.12.1
(`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`).

## Prior independent findings and round-one verification

### High - `Effects` changed Python's class-sensitive hash-bucket behavior

Prior trigger: insert a base `JaxprInputEffect(5)` and a derived input effect
with the same `input` into `Effects`. Python's `__eq__` compares cross-subclass
values by input (`jax/jax/_src/effects.py:100-104`) while `__hash__` includes
the concrete class (`:105-106`), so equal cross-class objects can occupy
different Python set buckets.

Round-one verification: addressed. `Effects` is now an explicit
`HashMap<u64, Vec<EffectValue>>` bucket collection (`src/_src/effects.rs:914-960`),
and insertion/lookup use `source_hash` and `source_eq`. The regression test
(`tests/effects_test.rs:177-189`) inserts both values and observes length two.
This preserves the source bucket quirk without violating ordinary Rust
`EffectValue` `Hash`/`Eq`.

### High - registry membership could deadlock on a re-entrant callback

Prior trigger: `Effect::is_instance_of` registers a type on the same registry
while `EffectTypeSet::contains` is evaluating membership. The old implementation
held the mutex across the callback (`src/_src/effects.rs` before round one,
lines 263-270), so the callback attempted to lock a non-reentrant mutex.

Round-one verification: addressed. The new implementation copies `TypeId`s under
the lock and invokes callbacks only after the guard is dropped
(`src/_src/effects.rs:281-293`). The regression callback registers
`UnitEffect` (`tests/effects_test.rs:203-220`) and the focused test completed.
The test is not time-bounded, so a future regression could hang the test
process; the source fix itself has the required snapshot/release ordering.

### High - `Ord` silently changed `ErrorEffect` source ordering ties

Prior trigger: two unequal typed error values have identical
`(str(error_type), (shape, str(dtype)))` projections. Python's
`ErrorEffect.__lt__` only compares that projection
(`jax/jax/_src/effects.py:71-76`), while dataclass equality remains typed. The
old Rust `Ord` implementation added pointer-identity tie-breaking and changed
`<`, `>`, and ordinary sorting.

Round-one verification: addressed. `Ord`/`PartialOrd` are absent. The new
`source_lt`/`source_le`/`source_gt`/`source_ge` implement the
`functools.total_ordering` formulas, and the unequal same-display regression
asserts source `<` is false and source `>` is true
(`tests/effects_test.rs:64-76`). `source_sort` uses stable sorting after a
fallible preflight (`src/_src/effects.rs:688-700`), so equal source keys retain
input order and no hidden identity tie-break remains.

### Medium - subclass equality/replacement required bespoke hooks

Prior trigger: the base Rust `JaxprInputEffect<I>` only downcast its exact Rust
type, while Python subclasses automatically inherit input-only equality and
`replace()` constructs `self.__class__(input)` (`jax/jax/_src/effects.py:94-106`).
Generic Rust code had no concrete-class-preserving replacement adapter.

Round-one verification: materially addressed for the supplied adapter. The
new `JaxprInputEffectClass` and `JaxprInputEffectAdapter` retain a source class
ID independently of the payload generic and preserve it through replacement
(`src/_src/effects.rs:786-906`; regression at `tests/effects_test.rs:191-201`).
The adapter's source hash remains class-sensitive while ordinary Rust hash uses
input only. This is not a universal automatic subclass mechanism: downstream
custom effect types still must use the adapter/implement the compatibility
hooks, so source parity depends on that integration contract.

## Additional independent round-one gap (resolved in round two)

### Medium - owner shape comparator is unavailable on the actual sort adapter

- Location: `src/_src/effects.rs:566-584, 637-668, 688-700`.
- Trigger: an owner has a valid `ShapeComparisonProvider` for unequal symbolic
  dimensions and needs to sort `ErrorEffect` values through the supplied
  `source_sort` API.
- Effect: `source_cmp_with` accepts the owner provider, but `source_sort` always
  calls `source_cmp` with the private default provider. Unequal symbolic values
  therefore return `SymbolicShapeComparisonUnavailable` from the real sorting
  path; there is no `source_sort_with` adapter to use the owner's comparator.
  This is preferable to inventing lexical order, but it leaves the owner-hook
  behavior incomplete where sorting is the consumer.
- Suggested fix: add a fallible `source_sort_with(effects, provider)` that
  preflights and stably sorts using `source_cmp_with`; retain the current
  default `source_sort` behavior for callers without a symbolic provider. Do
  not add a lexical fallback.

## Typed metadata and source-key checks

`ErrorType`/`DtypeValue` preserve typed erased equality and hashing while the
ordering projection uses only display strings. `ShapeDim` retains `BigInt` and
symbolic values without narrowing dimensions to `usize`; the default provider
does not lexically order unequal symbolic dimensions. The owner-provider test
(`tests/effects_test.rs:94-123`) confirms the intended extension point.

## Verification

Checks run without executing Python:

- `cargo test --test effects_test`: 13 passed, 0 failed.
- `cargo clippy --all-targets -- -D warnings`: passed.
- `cargo test --workspace --quiet`: all workspace targets passed (113 tests
  passed; zero-test targets also passed).
- `cargo fmt -- --check`: passed.

The local JAX source-root partition is
`jax-v0-12-1-partition-src-root-20261210` and contains the effects file,
`dataclasses.dataclass`, and `functools.total_ordering` nodes. No graph/index
state was changed. This review does not claim whole-project completion or
downstream effects-consumer parity.

## Round-two independent re-review

The round-one owner-comparator gap is addressed in the current source. This
section is independent verification, not a reproduction of an author report.

### Medium finding resolved - owner comparator now reaches the real sort path

`source_sort_with` accepts `ShapeComparisonProvider` and performs the actual
stable insertion sort through `source_cmp_with`
(`src/_src/effects.rs:725-745`). The provider-aware regression reverses two
symbolic shapes and observes the reordered result
(`tests/effects_test.rs:126-132`), proving that sorting does not fall back to
lexical symbolic ordering. Equal same-display, unequal typed errors remain
stable (`tests/effects_test.rs:134-140`).

### Error propagation and mutation behavior

The fallible insertion sort uses `?` directly and has no `expect`/panic path.
The failing-provider regression (`tests/effects_test.rs:143-163`) verifies an
error is returned. On an error after prior successful comparisons, the source
documented behavior is explicit partial in-place mutation; callers must not
assume the input slice is unchanged. No new ordering or identity tie-break was
introduced.

### Prior findings remain addressed

- `Effects` still uses explicit source-hash buckets and source equality.
- Registry membership still snapshots type IDs before callbacks, releasing the
  mutex before `is_instance_of` can re-enter.
- `ErrorEffect` still has no Rust `Ord`/`PartialOrd`; source relational helpers
  preserve same-key unequal ties rather than adding an identity tie-break.
- `JaxprInputEffectAdapter` still preserves its concrete source class ID across
  replacement independently of the input generic.

The registry reentrancy test remains unbounded (a regression could hang rather
than fail fast), but the implementation path is lock-free during callbacks.

### Low - stateful-provider error path is not covered by the focused test

`FailingShapeProvider` always returns `Err` on its first comparison
(`tests/effects_test.rs:143-163`). The implementation's direct `?` propagation
has no panic path, but the requested stateful case (one successful comparison
and swap followed by an error) is not exercised. Add a provider with an
internal call counter and assert `source_sort_with` returns the error after the
partial mutation, without relying on a panic-based test timeout.

Round-two checks run without Python execution:

- `cargo test --test effects_test`: 15 passed, 0 failed.
- `cargo clippy --all-targets -- -D warnings`: passed.
- `cargo test --workspace --quiet`: passed.
- `cargo fmt -- --check`: passed.

No Cargo/source/index files were changed by this review. This remains a scoped
effects review and makes no whole-project completion claim.
