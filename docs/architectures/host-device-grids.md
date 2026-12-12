[Index](README.md) | [Requirements](../requirements.md)

# Host device grids

Status: approved ndarray-based design under R-21, 2026-12-13. The bounded
DeviceGrid and v2/v3/v4i/v8i ring-handler batch is integrated with independent
safety review through `3c899ce`. The broader mesh handlers and assignment
arrays remain active. The prime-factor helper is a separate reviewed slice.
Current workspace evidence is recorded in [progress](../migration/progress.md).

`jax/_src/mesh_utils.py` uses external NumPy for device topology grids and
integer assignment matrices. Rust equivalents remain in
`src/_src/mesh_utils.rs`, following the upstream module hierarchy. Public
experimental aliases are wired when their corresponding APIs are implemented.

## DeviceGrid

Use Rust `ndarray` as the array engine and keep DeviceGrid a thin JAX
compatibility wrapper. Reuse its reshape, transpose, views, strides, and
indexing rather than implementing those operations from scratch. Store
identity-bearing device handles. Conversion and view operations preserve storage
aliases where the source does; advanced gathers create fresh storage while
retaining the same device objects. Do not clone devices into independent
metadata records or use display strings as identity keys.

The selected dependency is `ndarray` 0.17.2 with its standard features;
additional BLAS, parallelism, or serialization features are not required for
this host-metadata work. See the [crate documentation](https://docs.rs/ndarray/0.17.2/ndarray/).

Choose ownership by the tested JAX aliasing contract. In particular,
[`ArcArray`](https://docs.rs/ndarray/0.17.2/ndarray/type.ArcArray.html) is copy
on write: mutating a clone can break sharing. The wrapper must preserve
source-visible shared writes where required instead of assuming ArcArray
cloning alone supplies NumPy's mutable-view semantics.

Ordinary typed sequence/grid adapters share their operation core with narrow
fallible conversion, sequence, and device-access providers. Providers preserve
source call order, errors and their causes. They permit Rust callers to supply
existing host views without introducing a Python or NumPy runtime.

Keep locks short and release them before provider calls, arbitrary cloning,
formatting, or native work. Add thread-safety bounds only where the actual
ownership contract requires them; existing native client/device lifetime
constraints still apply.

These are host topology containers. JAX numerical arrays, tracing, transforms,
and native kernel execution retain their separate implementation and
verification requirements. `jax.numpy` remains fully in scope.

## Assignment arithmetic

Use an ndarray `Array2<i64>` for assignment matrices, adding a wrapper only
where JAX-specific behavior needs one.
Preserve source NumPy dtype and fixed-width arithmetic behavior at each
operation. Preserve arbitrary-precision `math.prod` and source validation
order before converting to allocation or indexing sizes. Do not replace
source overflow with an unrelated checked-error policy.

## Delivery and evidence

The first batch implements the minimal grid operations and the v2/v3 and
v4i/v8i ring handlers, preserving each branch's conversion/gather/reshape
order. Later batches cover assignment search, physical topology, remaining
handlers, public dispatch, and hybrid meshes.

Check shape, permutation, device identity, storage alias/copy behavior,
provider failures, and invalid-input ordering without executing Python.
Provider fixtures are host-algorithm evidence; real backend verification
requires the accepted native adapter and device lifecycle tests.

Exact source operations, graph roots, tests, and remaining dependencies are
specified in the [mesh host-array contract](../migration/contracts/mesh-utils-host-arrays.md).
