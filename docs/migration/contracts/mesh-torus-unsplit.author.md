# ND torus unsplit assignment

This slice ports the pinned JAX `_create_device_mesh_for_nd_torus` orchestration
from `jax/_src/mesh_utils.py:231-370`. It assigns logical axes in reverse
network-intensity order, tries stable physical-axis combinations from largest
subset to smallest, preserves the exact infeasible-axis `NotImplementedError`,
and delegates to the reviewed split-axis helper only when explicitly enabled.

The implementation uses the existing identity-preserving `DeviceGrid` and
`ndarray::Array2<i64>` assignment matrix. Physical dimensions remain arbitrary
precision while candidate products are compared with the source logical shape;
the final matrix conversion retains the established int64 boundary. Physical
transpose and logical reshape go through `DeviceGrid`, so handles and view
identity are preserved.

Rank-four TPU7/TPU7x priority is represented by an explicit optional
`DeviceGrid` metadata field. `from_vec` leaves this metadata absent, matching
`getattr(device, "device_kind", None)`; `from_vec_with_device_kind` records a
known source value without inspecting or guessing the Rust device type.
`_get_physical_tpu_mesh` carries the provider's already-read first-device kind
into its resulting grid. Unknown kinds therefore use the source's unchanged
combination order.

Both function and macro entry points are covered. The macro binds physical
mesh, shape, and optional split flag exactly once. Tests cover the direct JAX
assignment cases, identity-preserving reshape, exact failure text, split
delegation, singleton/BigInt shapes, live shape-provider traversal order,
TPU7 priority metadata, and root/facade macro parity.

This remains a bounded host-array helper. Public mesh dispatch, native device
ownership, external NumPy coercion, graph/index state, and backend validation
are outside this slice.
