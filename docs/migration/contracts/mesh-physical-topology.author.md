# Physical TPU topology and 7x host batch implementation

This slice implements the source-defined host topology helpers from pinned
JAX 0.12.1:

- `_get_physical_tpu_mesh` with position-wise coordinate extrema, independent
  live metadata phases, core-axis branches, object-grid hole detection, and
  identity-bearing `DeviceGrid` output;
- `_7x_create_device_mesh` with the source count/physical-shape fallbacks,
  repeated `_7X_TRAY_2x2x2_RING_ORDER`, original-input conversion after the
  physical gate, advanced gather, and reshape;
- direct functions plus root/source-facade macro forwards sharing one core.

`PhysicalDeviceInput` extends the accepted v5 provider boundary but does not
apply v5's sorted-device snapshot to physical topology. Its first-kind,
coordinate-list, max-core, min-core, placement, comparison, and diagnostic
representation methods are reacquired as separate source phases. Placement
retains the original `D` handles. The megacore diagnostic rereads
`core_on_chip` and uses the current device representation; no device `id`
field is invented.

The population product models NumPy's platform-default integer reduction with
modular fixed-width multiplication and an object/BigInt fallback when numeric
inference cannot represent a dimension. Python scalar multiplication against a
fixed-width result reports `OverflowError`; shape coercion and allocation use
the explicit overflow/memory error classes. No hardware-sized shortcut or
forced huge allocation test is used. The source supplies Python `int` values
for both `dims` and `cores_per_chip`, so mixed signed/unsigned NumPy scalar and
float-promotion cases are not reachable in this helper; if a future adapter
admits pretyped NumPy scalars, it must apply NumPy's documented signed,
unsigned, mixed, and object promotion rules rather than silently selecting
`i64`.

`mesh_physical_test.rs` is Rust-only host-provider evidence, not PJRT or real
TPU backend validation. It covers v2/v3, v5p, ordinary, 7x/7 multi-ring,
offset coordinates, identity, holes, all-comparison error propagation,
population/overflow boundaries, source order, fallback suppression, reshape
failure, and function/root/source-facade macro parity. Native descriptor
ownership and backend lifecycle remain Q-06/outside this batch; process and
slice metadata remain active for later hybrid/splitting work.
