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

The population product infers one representation across all Python-integer
dimensions before reduction: signed default integer, unsigned 64-bit integer,
float64 for a signed/unsigned mix, or object/BigInt when neither fixed-width
integer can represent every value. Fixed-width products use modular
multiplication and object products retain arbitrary precision. Python scalar
multiplication against a fixed-width result reports `OverflowError`; shape
coercion follows NumPy `intp` conversion and reports `ValueError("Maximum
allowed dimension exceeded")` before allocation. No hardware-sized shortcut or
forced huge allocation test is used. The source supplies Python `int` values
for both `dims` and `cores_per_chip`; if a future adapter admits pretyped
NumPy scalars, it must apply NumPy's documented signed, unsigned, mixed, and
object promotion rules rather than silently selecting `i64`.

Physical placement now reacquires fresh device handles and defers coordinate
and core reads until the source branch requests them. The temporary object
grid is an `ndarray::ArrayD<Option<D>>`; normalized negative coordinates use
the same axis semantics as ndarray indexing, holes remain `None` until the
complete comparison pass, and the original input sequence remains the source
of `_7x_create_device_mesh`'s final conversion.

`mesh_physical_test.rs` is Rust-only host-provider evidence, not PJRT or real
TPU backend validation. It covers v2/v3, v5p, ordinary, 7x/7 multi-ring,
offset coordinates, identity, holes, all-comparison error propagation,
population/overflow boundaries, source order, fallback suppression, reshape
failure, and function/root/source-facade macro parity. Native descriptor
ownership and backend lifecycle remain Q-06/outside this batch; process and
slice metadata remain active for later hybrid/splitting work.
