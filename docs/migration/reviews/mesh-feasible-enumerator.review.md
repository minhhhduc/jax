# Review: feasible mesh-assignment enumerator

Candidate reviewed: `e3b9678f9188a4d95015120cfa2fa13103244157` (`work/mesh-feasible-enumerator`), based on `f0d07be`.

Scope: `src/_src/mesh_utils.rs`, `src/macros/_src/mesh_utils.rs`,
`src/_src/deprecations.rs`, `tests/mesh_enumerator_test.rs`, and the candidate
contract. The comparison target is JAX 0.12.1 at
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`,
`jax/_src/mesh_utils.py:498-563` and
`jax/tests/mesh_utils_test.py:808-848`, together with the CPython 3.12
tuple/set sources and the NumPy 2.0 integer floor-divide source described by
the set-order contract.

## Findings

### P1 — physical-shape dtype discovery is narrowed before NumPy promotion

Location: `src/_src/mesh_utils.rs:1597-1606`.

Trigger: on the current 64-bit target, pass a physical dimension in the valid
`usize` range above `i64::MAX` (for example
`[i64::MAX as usize + 1]`) with a compatible one-row `Array2<i64>` assignment.

The source first constructs `np.array(physical_mesh_shape)`, whose dtype is
discovered from the Python integers. NumPy can select an unsigned integer
dtype for values that do not fit signed `int64`, and subsequent division then
uses NumPy's dtype-promotion rules. The Rust path unconditionally performs
`i64::try_from` and returns `OverflowError("Python integer too large to convert
to NumPy default integer")` before division. It therefore rejects values the
source can represent and also does not preserve the source's unsigned/mixed
promotion behavior. The conversion is additionally performed after the Rust
row-product/broadcast preparation, whereas the source evaluates the
`np.array(...)` operand before `np.prod(...)` in the division expression.
This is the NumPy 2.0 dtype-discovery/promotion boundary documented in the
[NumPy 2.0 type-promotion guide](https://numpy.org/doc/2.0/reference/arrays.promotion.html)
and [array-creation guide](https://numpy.org/doc/2.0/user/basics.creation.html);
it is not a Python-oracle claim.

Suggested minimum fix: retain physical-shape dtype discovery as an explicit
bounded host-array representation (at least signed `int64` versus unsigned
`uint64`, with the documented NumPy promotion path) before division; preserve
the source operand evaluation order. Add tests for values just above
`i64::MAX`, mixed signed/unsigned discovery, and conversion-versus-broadcast
error ordering. Do not solve this by blindly widening all arithmetic to
`BigInt`: the assignment product and resulting array retain their fixed-width
NumPy semantics.

### P2 — no regression exercises the CPython resize path

Location: `tests/mesh_enumerator_test.rs:22-38`.

The three source fixtures and the repeated-factor test produce at most four
unique tuples in a factor set. They do not force the CPython minimum table to
resize (the threshold is reached on the fifth unique insertion), nor do they
exercise a collision chain across a resize. The private adapter at
`src/_src/mesh_utils.rs:1440-1514` is source-specific and order-sensitive, so
the currently passing fixtures do not demonstrate its `fill` threshold,
rehash-by-final-slot order, or perturb/linear-nine interaction for the larger
finite set.

Suggested minimum fix: add a typed fixture with at least five unique
position-tuples (for example five factor-compatible physical axes and a
multiplicity-two factor), and assert the complete final-slot order and
cardinality. Keep this as a narrow CPython-3.12-x64 adapter test; do not
replace it with a generic Rust hash collection.

### P2 — signed floor-divide warning edge cases are not covered

Location: `tests/mesh_enumerator_test.rs:73-98`.

The implementation's visible branches cover zero divisors and statically
match the pinned NumPy loop for `i64::MIN / -1`, mixed-sign floor adjustment,
and divide-by-zero-before-overflow warning aggregation. The tests only cover
the zero-divisor path. They do not assert the `i64::MIN / -1` numeric result,
mixed-sign non-exact floor values, simultaneous divide-by-zero and overflow
warning order, or the promoted warning's cause chain. This is a verification
gap rather than a demonstrated algorithm defect; the candidate contract
correctly leaves NumPy per-context `seterr` behavior active.

Suggested minimum fix: add focused typed tests for those values and assert
warning category, message order, and `SourceError::cause()` when the shared
filter promotes the warning.

## What otherwise checked out

The lazy iterator defers factorization, host conversion, set construction,
and candidate allocation until `next()`, returns one terminal error and then
closes, and allocates a fresh `Array1<i64>` per yielded assignment. Factor-key
insertion order, position-based combinations with repeated axis values,
duplicate elimination, CPython 3.12 64-bit tuple hashing, linear-nine plus
perturb probing, load-triggered resize, rehash scan order, and final slot
iteration are consistent with the pinned contract by source inspection.
The mixed-radix outer product and empty-factor/logical-size-one behavior also
match the source. The root and facade macros use one shared implementation and
evaluate each argument once. No generic framework or new dependency was
introduced.

The warning-handler change correctly clones the handler while holding the
mutex and invokes it after the guard is dropped; the private `try_lock`
regression passes. Warning promotion maps to `RuntimeWarning` and retains the
provider error as a `SourceError` cause. Global warning-state tests were run
in their existing serialized integration-test binary.

## Checks

- `cargo test --test mesh_enumerator_test -- --nocapture`: 6 passed.
- `cargo clippy --test mesh_enumerator_test -- -D warnings`: passed.
- `cargo test --test deprecation_test --test mesh_utils_test -- --nocapture`:
  17 + 6 passed.
- `cargo clippy --test deprecation_test --test mesh_utils_test -- -D warnings`:
  passed.
- `cargo test --lib -- --nocapture`: 9 passed.
- `cargo fmt --all -- --check`: passed.
- `git diff --check`: passed.

No full workspace test was run. The candidate Rust GitNexus index is stale for
this SHA; no index or graph mutation was performed. Upstream source and the
project-local set-order contract were inspected directly. The split caller,
torus/public/hybrid callers, 32-bit CPython parity, dynamic coercion, NumPy
`seterr` state, and native/backend execution remain active frontiers.
