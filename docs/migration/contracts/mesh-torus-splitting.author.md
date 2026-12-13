# ND torus split-axis implementation

This slice ports `_create_device_mesh_for_nd_torus_splitting_axes` from the
pinned JAX 0.12.1 source (`f89b64d`, `jax/jax/_src/mesh_utils.py:406-480`).
The Rust implementation is `src/_src/mesh_utils.rs` and its hygienic
function-like forward is in `src/macros/_src/mesh_utils.rs`.

The helper computes the physical `np.prod` before reading the logical-shape
provider, then caches that provider result once and applies the existing
platform-aware signed/unsigned/float/object product adaptation. It preserves
the exact source mismatch diagnostic, initializes an `Array2<i64>` assignment
matrix, processes logical axes in reverse order, and delegates candidate
enumeration, preference, and logical-mesh generation to the existing shared
helpers. A successful result preserves the existing `DeviceGrid` device
handles. Provider errors stop during the initial shape read and are not
retried during final mesh generation.

Focused coverage in `tests/mesh_torus_splitting_test.rs` includes all six
source split-axis assignment fixtures, device-handle identity, mismatch text,
provider call/failure order, and root/facade macro evaluation-once parity.

This slice does not wire the public `create_device_mesh` or unsplit torus
dispatch, add native code, add an external NumPy runtime, or mutate graph
state. Those callers remain active frontiers.
