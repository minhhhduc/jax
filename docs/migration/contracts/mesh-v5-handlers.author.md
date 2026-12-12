# Mesh-utils TPU v5e/v5p implementation notes

This slice ports the pinned JAX 0.12.1 coordinate-sorting handlers
_v5e_create_device_mesh and _v5p_create_device_mesh to
src/_src/mesh_utils.rs. It adds the four source ring-order constants and
function-like macro forwards in src/macros/_src/mesh_utils.rs.

DeviceMetadataInput is a narrow Rust seam for the source's two independent
coordinate passes and ordered conversion. The first pass computes the
lexicographic maximum tuple using arbitrary-precision BigInt values; only
the winning tuple is destructured into three bounds. The second pass first
materializes a captured device-handle vector, then reads each coordinate once,
caches its reversed-coordinate sort key, and uses stable sorting. Conversion
consumes those captured handles rather than resolving sorted indices against a
live provider, matching Python's `sorted(devices, key=...)` identity and phase
boundary. Missing coordinates use the source (0, 0, 0) default. Provider
errors and malformed winning tuples stop before conversion, while malformed
non-winning tuples remain sortable as in the source.

Successful branches convert the sorted identity-bearing device order, perform
an ndarray-backed advanced gather, then reshape. Unsupported topology/count
branches return None and do not convert devices. Branch-specific repeated
length probes and the v5e 4x4 max(mesh_shape) probe retain source order.
DeviceGrid's accepted no-arbitrary-callback-under-borrow and raw-view safety
invariants remain unchanged.

The focused mesh_v5_test.rs suite covers v5e ring, iota, 2x2, and 4x4
branches; v5p 2x2x2; stable equal-key sorting and captured Arc identity under
key-time and later-length provider mutation; default and malformed
coordinates; two-pass provider failures; fallback conversion suppression;
shape failure stopping the final length probe and conversion; and
direct/root/source-facade macro parity with independently counted single
evaluation for v5e and v5p. No public dispatch, 7x physical topology,
assignment/splitting, hybrid mesh, native device descriptor, or experimental
public alias is claimed. The source file has no decorators, so the
decorator-to-macro map has no applicable entry; R-10 function-like macro parity
is provided separately.

Read-only local GitNexus queries used the explicit upstream repository
identifier jax. The pinned index reports commit
f89b64d60e936e8612f15d8d5dd0c0003d5007fb; v5e and v5p have no static
incoming/outgoing edges because they are selected through the handler table.
The create_device_mesh context confirms callers in sharding_impls,
experimental topologies, and mesh tests, plus outgoing canonicalization,
physical-mesh, torus, transpose, and xla_bridge device dependencies. No graph
or index was refreshed or mutated.
