# ND torus split-axis implementation

This slice ports `_create_device_mesh_for_nd_torus_splitting_axes` from the
pinned JAX 0.12.1 source (`f89b64d`, `jax/jax/_src/mesh_utils.py:406-480`).
The Rust implementation is `src/_src/mesh_utils.rs` and its hygienic
function-like forward is in `src/macros/_src/mesh_utils.rs`.

The helper computes the physical `np.prod`, then reads the live logical-shape
provider for the logical `np.prod` phase. If the populations mismatch, it
reports the error immediately without reading the provider again. On a
matching population it reads the provider a second time for the source
`tuple(mesh_shape)` phase before initializing the `Array2<i64>` assignment
matrix. This preserves source evaluation order for stateful or fallible
providers while retaining the existing platform-aware signed/unsigned/float/
object product adaptation. The logical mismatch diagnostic uses the narrow
existing representation distinction: vector inputs render as lists, while
slice/array and custom inputs retain tuple rendering. The helper processes
logical axes in reverse order and delegates candidate enumeration, preference,
and logical-mesh generation to the existing shared helpers. A successful result
preserves the existing `DeviceGrid` device handles.

Focused coverage in `tests/mesh_torus_splitting_test.rs` includes all six
source split-axis assignment fixtures, device-handle identity, mismatch text,
wide-product and `None` behavior, first-product/second-tuple provider values,
second-phase failure order, mismatch short-circuiting, list/tuple diagnostics,
and root/facade macro evaluation-once parity.

This slice does not wire the public `create_device_mesh` or unsplit torus
dispatch, add native code, add an external NumPy runtime, or mutate graph
state. Those callers remain active frontiers.
