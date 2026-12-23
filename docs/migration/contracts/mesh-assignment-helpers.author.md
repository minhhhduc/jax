# Mesh assignment helper implementation contract

Status: bounded implementation slice on `work/mesh-assignment-helpers`, based
on JAX 0.12.1 source revision
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`. This slice implements only
`_prefer_first_logical_axis_assignment` and `_generate_logical_mesh`.
Enumeration, unsplit/split torus construction, public dispatch, and native
provider boundaries remain active.

## `_prefer_first_logical_axis_assignment`

The function accepts owned `ndarray::Array1<i64>` candidates, a physical shape,
and an `Array2<i64>` assignment matrix. It returns `Result<bool, SourceError>`
so malformed rank/length inputs retain the crate's typed source taxonomy; valid
source inputs return the same boolean preference.

Its three comparisons are evaluated in source order:

1. Multiply entries equal to their corresponding physical axis size.
2. Count entries equal to a nontrivial physical axis size (`> 1`).
3. Compute row products of the existing assignment and multiply candidate
   entries exactly where the row product is `> 1`.

The third predicate is intentionally literal, even though the source comment
describes a non-overlap heuristic. Every product uses wrapping signed `i64`
arithmetic, matching the internal NumPy `int64` product. Empty selections use
the scalar identity one, which compares like NumPy's empty `float64` product.
Ties use reverse lexicographic array order.

Physical-shape equality retains exact integer semantics at the typed boundary:
the implementation compares a nonnegative candidate with `usize` directly and
does not narrow the physical shape through `i64`. This follows NumPy 2.0's
integer-scalar rich-comparison path in
[`scalarmath.c.src`](https://raw.githubusercontent.com/numpy/numpy/v2.0.0/numpy/_core/src/umath/scalarmath.c.src),
which converts the scalar with `PyNumber_Index` and compares it to an exact
`PyLong` using `PyObject_RichCompareBool` (lines 1818--1835). Consequently a
physical shape wider than `int64` is an ordinary unequal value, not an
`OverflowError`; negative candidates remain unequal to the nonnegative shape.

## `_generate_logical_mesh`

The helper builds and validates the physical axis labels first, using ndarray
`insert_axis`/`broadcast` and flattening them in C order. Only after that
physical broadcast succeeds does it obtain the logical rank from the
`MeshShapeInput` provider and build the logical labels. This ordering is
observable for fallible shape providers. It then reshapes the identity-bearing
`DeviceGrid` using the C-order assignment values, stably sorts
`(logical_axis, physical_axis, original_position)` triples, transposes through
`DeviceGrid`, and performs the final requested reshape.
The empty triple sequence returns the source-shaped unpack failure after the
physical reshape step. Shape conversion, negative dimensions, product checks,
rank checks, and transpose permutation errors are delegated to the existing
`DeviceGrid`/`MeshShapeInput` boundary. Broadcast failures at this typed
boundary use NumPy 2.0's `nditer` diagnostic form, including source and
requested shape tuples. The physical shape comes from `physical_mesh.shape`,
so its tuple lookup uses the source tuple diagnostic (`IndexError: tuple index
out of range`); an assignment-row lookup uses
NumPy's one-dimensional index form (`index N is not out of bounds for axis 0
with size M`). Dynamic Python sequence coercion remains outside this typed
adapter and is not claimed here.

Device values are never converted to strings or reconstructed. `DeviceGrid`
views/copies and identity-bearing handles carry the source values through the
transpose and reshape path; the helper does not introduce another array
engine.

## Function and macro forms

Both helpers have hygienic function-like bang forwards in the root macro
namespace and `macros::_src::mesh_utils`. Each macro binds every expression
once before forwarding to the shared function. No decorator mapping applies:
these are ordinary internal functions, not Python decorators.

## Verification and active remainder

`tests/mesh_assignment_test.rs` covers all three preference criteria, the
literal third predicate, signed overflow, lexical ties, source-shaped index
diagnostics, ndarray label order, identity-bearing handles, shape and
empty-zip failures, physical-before-logical provider order, BigInt shape
inputs, and root/source macro evaluation count. The helper subtree remains active
until the enumerator's CPython `set(combinations(...))` ordering, callers, and
the full torus path are separately implemented and reviewed.
