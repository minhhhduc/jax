# DeviceGrid compatibility correction

Status: implementation candidate, 2026-12-13. This follow-up is isolated in
`work/mesh-grid-compat-fix`; it is not graph or source-completion evidence.

The pinned NumPy host-array boundary defines `len(ndarray)` as axis zero and
raises `TypeError("len() of unsized object")` for a rank-zero array. Therefore
`DeviceInput<DeviceGrid>::device_len` reports `shape[0]`, while the generic
`DeviceGrid::len` remains the total element count used for reshape validation.
The v2/v3 and v4i/v8i handlers consequently preserve their source branch
selection for multidimensional device grids.

Reshape normalization follows NumPy's `_fix_unknown_dimension`: any negative
dimension is the one inferred dimension, at most one is allowed, and the
inferred size is computed from the arbitrary-precision product before host
narrowing. Zero-known-product and non-divisible cases retain the source
`ValueError` class and tuple-shaped diagnostic. Actual view/copy reshape still
delegates to ndarray; this helper only normalizes source shape metadata.

Advanced gathers retain ndarray selection and copy behavior. Positive
out-of-bounds indices now return `IndexError` with NumPy's axis/size/index
diagnostic ordering. Rank-zero length and shape errors are reported before
conversion, preserving handler operation order.

The implementation does not add a NumPy runtime, a custom array engine, or
native/device behavior. Remaining uncertainty is limited to source `intp`
overflow wording for dimensions beyond the host allocation boundary; the
typed adapter keeps `BigInt` until that boundary and documents its existing
host-limit diagnostic rather than silently narrowing.

Regression coverage adds axis-zero versus flattened length, rank-zero length,
single and multiple unknown dimensions, zero-product inference failures,
source-shaped gather errors, and v2/v4 handlers fed a `[4, 2]` grid. Existing
view aliasing, negative strides, identity, reentrant clone, provider ordering,
and v5 metadata tests remain in the focused suite.
