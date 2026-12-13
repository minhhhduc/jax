# Independent re-review: mesh assignment helper fix

Status: reviewed at candidate commit
`8deba1b78e2bd7aa886f6094d4a8a4fd0f5ad475` (`preserve exact physical shape
comparison`). This is a re-review of the P2 findings recorded against
`f659240a3c5c62c5911b76773bbd646fef0b1164`; it covers only
`_prefer_first_logical_axis_assignment` and `_generate_logical_mesh`.

## Findings

No actionable finding remains in this fix round.

The prior provider-order defect is corrected at
`src/_src/mesh_utils.rs:1455-1464`: the physical label broadcast completes
before `MeshShapeInput::shape_len()` is called. The counted failing-provider
tests demonstrate both source phases: with physical shape `(2,1)` and target
assignment shape `(1,1)`, the physical broadcast returns first and the
provider is called zero times with `ValueError`:

`operands could not be broadcast together with remapped shapes [original->remapped]: (2,1) and requested shape (1,1)`

When the physical broadcast succeeds, the provider is called once and its
`ProviderError("logical mesh shape length failed")` is returned. This rejects
the old eager implementation and verifies call order/count.

The broadcast adapter uses the compact NumPy-compatible shape formatter at
`src/_src/mesh_utils.rs:1439-1452`. Logical broadcast failure is covered with
the exact candidate diagnostic:

`operands could not be broadcast together with remapped shapes [original->remapped]: (1,3) and requested shape (2,2)`

The typed tuple physical-shape boundary now returns `IndexError("tuple index
out of range")` when a candidate exceeds `physical_mesh_shape`. Assignment
row indexing returns `IndexError("index 1 is out of bounds for axis 0 with
size 1")`. These are exercised directly and occur in source iteration order.

Physical-shape comparison no longer narrows `usize` through `i64`:
`usize::try_from(value).ok() == Some(shape)` is mathematically exact for
nonnegative `i64` candidates, negative candidates, and shapes wider than
`i64`. The `usize::MAX` regression confirms no spurious `OverflowError` and
preserves the reverse-lexical tie result. This matches the pinned NumPy 2.0
integer-scalar rich-compare path (`PyNumber_Index` followed by exact
`PyObject_RichCompareBool` in `scalarmath.c.src:1818-1835`).

The original helper behavior remains intact: literal rule 3 uses
`assigned_physical_mesh_shape[i] > 1`; wrapping `i64` products and empty
identities remain source-shaped; labels broadcast/flatten in C order; physical
reshape precedes sorting and transpose; identity-bearing devices and macro
evaluation order remain preserved.

## Verification

Candidate SHA: `8deba1b78e2bd7aa886f6094d4a8a4fd0f5ad475`.

- `cargo test --test mesh_assignment_test`: 11 passed.
- `cargo clippy --test mesh_assignment_test -- -D warnings`: passed.
- `cargo fmt --all -- --check`: passed.
- `git diff --check`: passed.

The test set covers all three preference rules, wide-shape comparison,
physical/assignment index diagnostics, physical-before-logical provider order,
logical broadcast diagnostics, empty triples, shape conversion, device
identity/order, and root/source macro forwarding.

## Remaining active frontiers

The feasible assignment enumerator and its CPython set/combinations ordering,
public mesh dispatch, unsplit/split torus callers, device metadata/provider
boundaries, and native integration remain active. This review does not claim
those subtrees complete, nor does it refresh or mutate the stale primary Rust
index or any upstream graph.
