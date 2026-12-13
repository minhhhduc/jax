# ND torus unsplit assignment

This slice ports the pinned JAX `_create_device_mesh_for_nd_torus` orchestration
from `jax/_src/mesh_utils.py:231-370`. It assigns logical axes in reverse
network-intensity order, tries stable physical-axis combinations from largest
subset to smallest, preserves the exact infeasible-axis `NotImplementedError`,
and delegates to the reviewed split-axis helper only when explicitly enabled.

The implementation uses the existing identity-preserving `DeviceGrid` and
`ndarray::Array2<i64>` assignment matrix. Candidate products reuse the shared
NumPy population classifier, so signed/unsigned/object/float dtype selection
and fixed-width wrapping occur before comparison with the Python integer
logical size; they are not replaced by an arbitrary-precision fold. Physical
transpose and logical reshape go through `DeviceGrid`, so handles and view
identity are preserved. Empty dimensions remain virtual even when later shape
components would overflow a host product.

Rank-four TPU7/TPU7x priority uses the narrow fallible `DeviceKindInput`
protocol on the actual current flat-zero handle. Missing metadata is `None`,
while provider errors propagate. The handle is cloned as an `Rc` under only a
short storage borrow, then queried after that borrow is released. Consequently
transpose, reshape-copy, gather, replacement, and other views observe the
metadata of their current first handle rather than a cached grid-wide value.
Unknown kinds use the source's unchanged combination order; an empty rank-four
grid raises the first-handle index error before priority matching.

Both function and macro entry points are covered. The macro binds physical
mesh, shape, and optional split flag exactly once. Tests cover the direct JAX
assignment cases, identity-preserving reshape, exact failure text, split
delegation, singleton/BigInt shapes, live shape-provider traversal order,
TPU7 priority metadata, and root/facade macro parity.

The source shape provider is traversed independently for initial assignment
list construction, reversed logical-axis enumeration, output assignment rank,
and final reshape/delegation. This remains a bounded host-array helper. Public mesh dispatch, native device
ownership, external NumPy coercion, graph/index state, and backend validation
are outside this slice.
