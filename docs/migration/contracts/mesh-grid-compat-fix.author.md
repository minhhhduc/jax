# DeviceGrid compatibility correction

Status: implementation candidate, 2026-12-13. This follow-up is isolated in
`work/mesh-grid-compat-fix`; it is not graph or source-completion evidence.

The pinned NumPy host-array boundary defines `len(ndarray)` as axis zero and
raises `TypeError("len() of unsized object")` for a rank-zero array. Therefore
`DeviceInput<DeviceGrid>::device_len` reports `shape[0]`, while the generic
`DeviceGrid::len` remains the total element count used for reshape validation.
The v2/v3 and v4i/v8i handlers consequently preserve their source branch
selection for multidimensional device grids.

Reshape normalization follows NumPy's `PyArray_IntpConverter` followed by
`_fix_unknown_dimension`: dimensions are first converted to signed `npy_intp`
(`isize` here), with oversized values returning the exact
`ValueError("Maximum allowed dimension exceeded")`; rank 65 and above are
rejected at NumPy's 64-axis boundary. Only then does the adapter scan for one
negative inferred dimension and multiply nonnegative dimensions sequentially,
returning the source mismatch before a later dimension can hide an earlier
overflow. Zero-known-product and non-divisible cases retain the source
`ValueError` class and NumPy's compact shape formatting (no spaces, leading
negative axes omitted, later negatives rendered as `newaxis`). Actual
view/copy reshape still delegates to ndarray; this helper only normalizes
source shape metadata.

Advanced gathers retain ndarray selection and copy behavior. Positive
out-of-bounds indices now return `IndexError` with NumPy's axis/size/index
diagnostic ordering. Rank-zero length and shape errors are reported before
conversion, preserving handler operation order.

The implementation does not add a NumPy runtime, a custom array engine, or
native/device behavior. The pinned NumPy 2.0 conversion and shape sources are
the authority for the signed host boundary and diagnostics; `BigInt` is kept
until that boundary rather than silently narrowed.

Regression coverage adds axis-zero versus flattened length, rank-zero length,
single and multiple unknown dimensions, zero-product inference failures,
source-shaped gather errors, and v2/v4 handlers fed a `[4, 2]` grid. Existing
view aliasing, negative strides, identity, reentrant clone, provider ordering,
and v5 metadata tests remain in the focused suite.

The final rank-compatibility correction also maps NumPy's rank-zero fancy
indexing failure to `IndexError("too many indices for array: array is
0-dimensional, but 1 were indexed")`. It guards both direct scalar gathers
and the v2/v3 non-eight branch after a shape provider reports a last dimension
of eight but later yields a zero-rank reshape. This prevents Rust rank
underflow while retaining the source error phase; generic non-rank-zero axis
validation remains unchanged.
