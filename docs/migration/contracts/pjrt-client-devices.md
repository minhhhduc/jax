# PJRT client devices contract

Status: source-verified implementation contract for the next direct PJRT C
API slice. This document does not implement a backend, choose a platform or
artifact, reopen the client callback-factory policy, or claim real native
backend execution.

## Authorities and wrapper boundary

The baseline is JAX 0.12.1 at commit
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`. The PJRT declaration authority is
the unchanged header from XLA revision
`97b8433b3ed82b78b742f751d2c7f510e5d78d25`:
`jaxlib/native/xla/pjrt/c/pjrt_c_api.h` in the native worktree, or the
[pinned upstream header](https://github.com/openxla/xla/blob/97b8433b3ed82b78b742f751d2c7f510e5d78d25/xla/pjrt/c/pjrt_c_api.h).

The Python wrapper is an aliasing/orchestration layer, not an ABI to call:

- `jax/jaxlib/xla_client.py:307-345` aliases `Device` and `Client` to the
  native `_xla` classes.
- `jax/jax/_src/xla_bridge.py:995-1049` implements `device_count`,
  `local_device_count`, and `devices` by calling client methods.
- `jax/jax/_src/xla_bridge.py:1123-1139` implements `process_index` by
  calling the selected client's method.
- `jax/jaxlib/py_client.cc:123-199` creates and caches Python device wrappers,
  returns all/addressable devices, and looks up an addressable device by local
  hardware ID.
- `jax/jaxlib/py_client.h:106-139` supplies client platform normalization,
  raw platform/version, and process index.
- `jax/jaxlib/py_device.cc:62-91,250-276` supplies device ID,
  process-index, platform normalization, kind, local-hardware-ID, string and
  repr behavior. `PyDevice` retains a strong `PyClient` reference while its
  native device pointer is borrowed; the strong wrapper reference is part of
  the required source semantics.

The corresponding pinned C++ wrapper implementation confirms that client
device arrays are the client's stored vectors, lookup converts global and
local IDs to the native PJRT ID types, and device descriptions are embedded in
the device wrapper:
[client operations](https://raw.githubusercontent.com/openxla/xla/97b8433b3ed82b78b742f751d2c7f510e5d78d25/xla/pjrt/c/pjrt_c_api_wrapper_impl.cc#L581-L659),
[description/device operations](https://raw.githubusercontent.com/openxla/xla/97b8433b3ed82b78b742f751d2c7f510e5d78d25/xla/pjrt/c/pjrt_c_api_wrapper_impl.cc#L1474-L1596).

Rust must call the PJRT C table directly. It must not call `_xla`, nanobind,
IFRT Python wrappers, CPython, or external NumPy. The existing client-create
implementation and loader lease remain prerequisites. Its reviewed
callback-error-factory abort policy is an existing R-19 gate; this slice does
not choose or reopen it.

## Bounded operation set

The implementation should add these operations to the existing
`PjrtClientApi`/`PjrtClient` boundary:

1. Client metadata: platform name, process index, and platform version.
2. Client enumeration: all devices and addressable devices.
3. Client lookup: global device ID and addressable local hardware ID.
4. Device metadata: description, ID, process index, device kind, debug string,
   user-facing string, addressability, and local hardware ID.

The following adjacent table slots are deliberately not part of this slice:
client addressable memories, compile/default assignment/host-buffer creation,
device attributes, device memories/statistics, buffers, and executables.
Topology description is also excluded, but its client slot is a later
append-only field rather than part of this prefix. A table prefix must still be
physically readable through the last target slot; skipped slots are not read or
required to be non-null.

### API-table slots and end coverage

The existing prefix is 40 bytes on the 64-bit target (`struct_size`, extension
pointer, and `PJRT_Api_Version`). Each API function pointer is 8 bytes. The
following are byte offsets from the beginning of `PJRT_Api`; ranges are
`[offset, offset + 8)`:

| slot | offset | status |
| --- | ---: | --- |
| `PJRT_Client_Create` | 120 | existing |
| `PJRT_Client_Destroy` | 128 | existing |
| `PJRT_Client_PlatformName` | 136 | bind |
| `PJRT_Client_ProcessIndex` | 144 | bind |
| `PJRT_Client_PlatformVersion` | 152 | bind |
| `PJRT_Client_Devices` | 160 | bind |
| `PJRT_Client_AddressableDevices` | 168 | bind |
| `PJRT_Client_LookupDevice` | 176 | bind |
| `PJRT_Client_LookupAddressableDevice` | 184 | bind |
| `PJRT_Client_AddressableMemories` | 192 | skip |
| `PJRT_Client_Compile` | 200 | skip |
| `PJRT_Client_DefaultDeviceAssignment` | 208 | skip |
| `PJRT_Client_BufferFromHostBuffer` | 216 | skip |
| `PJRT_DeviceDescription_Id` | 224 | bind |
| `PJRT_DeviceDescription_ProcessIndex` | 232 | bind |
| `PJRT_DeviceDescription_Attributes` | 240 | skip |
| `PJRT_DeviceDescription_Kind` | 248 | bind |
| `PJRT_DeviceDescription_DebugString` | 256 | bind |
| `PJRT_DeviceDescription_ToString` | 264 | bind |
| `PJRT_Device_GetDescription` | 272 | bind |
| `PJRT_Device_IsAddressable` | 280 | bind |
| `PJRT_Device_LocalHardwareId` | 288 | bind |

The required byte end is therefore
`PJRT_CLIENT_DEVICES_API_END = 296` on 64-bit. This is an end offset, not the
full `sizeof(PJRT_Api)`. The binder must reject a reported API `struct_size`
below 296 before reading any target slot and must reject a null target
function pointer. It must retain the copied callbacks and the strong loader
lease in `PjrtClient`, just as the existing create/destroy operations do.
`PJRT_Client_TopologyDescription` is not in this prefix: the pinned header
places it much later in the append-only table, after topology-description
slots and several other additions, so this slice neither reads nor binds it.
On other pointer-width targets, `offsetof` and `sizeof` from a C probe are the
authority; the constants must not be hard-coded from this table. The corrected
end (296 on the current 64-bit target) must be used by the prefix check and
slot-coverage probe.

### Argument records

The pinned header uses `PJRT_STRUCT_SIZE(record, last_field)`, which can be
smaller than the padded C `sizeof(record)` when the last field is an `int` or
`bool`. Expected 64-bit offsets and macro sizes are:

| record | important field offsets | `PJRT_STRUCT_SIZE` | typical C `sizeof` |
| --- | --- | ---: | ---: |
| `PJRT_Client_PlatformName_Args` | client 16, name 24, name_size 32 | 40 | 40 |
| `PJRT_Client_ProcessIndex_Args` | client 16, process_index 24 | 28 | 32 |
| `PJRT_Client_PlatformVersion_Args` | client 16, version 24, version_size 32 | 40 | 40 |
| `PJRT_Client_Devices_Args` | client 16, devices 24, count 32 | 40 | 40 |
| `PJRT_Client_AddressableDevices_Args` | client 16, devices 24, count 32 | 40 | 40 |
| `PJRT_Client_LookupDevice_Args` | client 16, id 24, device 32 | 40 | 40 |
| `PJRT_Client_LookupAddressableDevice_Args` | client 16, local ID 24, device 32 | 40 | 40 |
| `PJRT_DeviceDescription_Id_Args` | description 16, id 24 | 28 | 32 |
| `PJRT_DeviceDescription_ProcessIndex_Args` | description 16, process index 24 | 28 | 32 |
| `PJRT_DeviceDescription_Kind_Args` | description 16, kind 24, size 32 | 40 | 40 |
| `PJRT_DeviceDescription_DebugString_Args` | description 16, string 24, size 32 | 40 | 40 |
| `PJRT_DeviceDescription_ToString_Args` | description 16, string 24, size 32 | 40 | 40 |
| `PJRT_Device_GetDescription_Args` | device 16, description 24 | 32 | 32 |
| `PJRT_Device_IsAddressable_Args` | device 16, bool 24 | 25 | 32 |
| `PJRT_Device_LocalHardwareId_Args` | device 16, local ID 24 | 28 | 32 |

Every record must set its exact macro size, a null extension chain, and all
input/output fields. The output fields should start null/zero/false. The
operation must call the slot once, convert and destroy a returned native error
before inspecting output fields, and never adopt output handles from an error
path. A null native error followed by a null required output is a malformed
success and must be reported as an adapter error.

## Native semantics and Rust ownership

The header states that client platform strings and lookup devices are owned by
the client; enumeration arrays contain client-owned device pointers. The
wrapper returns the stored vectors without transferring or freeing them. A
device description is obtained from its device and is likewise not caller
owned. There is no destroy operation for any device or description in this
slice.

The safe direct-FFI Rust representation must preserve the source ownership
semantics. The C API gives devices and their descriptions the client's
lifetime, while JAX's `PyDevice` stores a strong `nb_class_ptr<PyClient>`;
`PyClient::Initialize`, `GetPyDevice`, and enumeration/lookup all construct
devices with that retained client. A Rust borrowed view alone would therefore
be a semantic narrowing: it would make a device unusable immediately after its
originating `PjrtClient` handle is dropped.

Use one small shared client owner:

```text
PjrtClient                 cheap handle to Rc<PjrtClientInner>
  └─ PjrtClientInner        PJRT_Client + exact callbacks + callback state + loader lease
       └─ PjrtDevice         NonNull<PJRT_Device> + cloned PjrtClient owner token
            └─ description   temporary NonNull<PJRT_DeviceDescription>
```

`PjrtClientInner` performs the one `PJRT_Client_Destroy` call from its `Drop`,
after the last `PjrtClient` or `PjrtDevice` owner is gone. The existing
`PjrtClient::destroy(self)` operation may relinquish its handle, but must not
destroy the native client while device owners remain. The inner owner keeps the
exact copied callbacks, callback state, and strong loader/DSO lease alive until
that final destruction; no raw pointer or `'static` lifetime extension may
simulate this. `PjrtClient` and `PjrtDevice` remain non-`Send`, non-`Sync`, and
non-`Copy` unless a separate native thread-safety contract is established.
`PjrtDevice::client()` returns a borrow of its owner handle, and an explicit
client-handle clone (if exposed) only increments the shared owner count; it
never duplicates or independently destroys the native client. Description
handles are temporary and must not be stored without the same owner token.

This is the Rust equivalent of C++ `PyDevice`'s strong `PyClient` reference:
Python device objects can outlive the originating Python client variable, while
the shared Rust owner ensures the native client remains valid for every foreign
call.

The wrapper should not derive value equality. If identity equality or hashing
is exposed, use the native device pointer (and client identity where needed),
matching `PyDevice`'s Python object-identity rule. Enumeration order is the
order returned by PJRT; do not sort or deduplicate it in this layer.

## Getter mapping and source-defined behavior

| Rust-facing value | Native calls and behavior |
| --- | --- |
| client raw platform | `PJRT_Client_PlatformName`; copy exactly `platform_name[0..size]` while client lives |
| client `platform` | Apply the pinned compatibility shim: `cuda`, `rocm`, and `oneapi` become `gpu`; all other names remain unchanged |
| client platform version | `PJRT_Client_PlatformVersion`; copy bytes while client lives |
| client process index | `PJRT_Client_ProcessIndex`; preserve signed `int` as `i32` |
| `devices()` | `PJRT_Client_Devices`; preserve order and return owned device handles retaining the shared client owner |
| `addressable_devices()` | `PJRT_Client_AddressableDevices`; preserve order and return owned device handles retaining the shared client owner |
| lookup by ID | `PJRT_Client_LookupDevice`; input is the global device ID used by `PJRT_DeviceDescription_Id` |
| lookup by local hardware ID | `PJRT_Client_LookupAddressableDevice`; input is the local hardware ID used by `PJRT_Device_LocalHardwareId` |
| device `id` | Get description, then `PJRT_DeviceDescription_Id` |
| device `process_index` | Get description, then `PJRT_DeviceDescription_ProcessIndex`; this may differ from client process index |
| device `device_kind` | Get description, then `PJRT_DeviceDescription_Kind`; copy the explicit byte range |
| device `str` | Get description, then `PJRT_DeviceDescription_DebugString`; copy the explicit byte range |
| device `repr` | Get description, then `PJRT_DeviceDescription_ToString`; copy the explicit byte range |
| device addressability | `PJRT_Device_IsAddressable` |
| device `local_hardware_id` | Call `IsAddressable` first. If false, return `None` without calling the local-ID slot. If true, call `PJRT_Device_LocalHardwareId`; map `-1` to `None`, otherwise return the signed ID |
| device `platform` | Delegate to the owning client's normalized platform; PJRT C has no separate device-platform slot |

The explicit byte sizes are authoritative; do not assume NUL termination. A
nonzero string size requires a non-null pointer and checked range/alignment
before copying. A zero-sized string may have a null pointer. For arrays,
zero count may have a null pointer; a nonzero count requires a non-null array
pointer and every element must be non-null. Invalid native output is an owned
Rust error, not undefined behavior or a fabricated empty device.

## C ABI probe and fixture plan

The next worker should extend the existing real C fixture
`jaxlib/native/tests/pjrt_client.c` (compiled against the pinned header) and
`jaxlib/tests/pjrt_client_test.rs`; no fake backend or production native
algorithm is needed. The fixture should export or print:

- every target API slot offset above, the skipped-slot offsets used to prove
  ordering, `PJRT_CLIENT_DEVICES_API_END`, `sizeof(PJRT_Api)`, and alignment;
- `offsetof` for each listed argument field, each
  `PJRT_STRUCT_SIZE` macro, and each C `sizeof` so scalar-tail padding is
  detected; and
- deterministic callbacks covering client metadata, ordered all/addressable
  arrays, global/local lookup, description metadata, addressability, local IDs,
  empty strings/arrays, null success outputs, native errors, and malformed
  nonzero-count/null-array results.

The Rust tests must compare probe values to `offset_of!`/checked constants,
exercise error conversion and cleanup through the same API, check that device
handles remain usable after their originating client handle is dropped, and
verify that loader close is refused until the final client/device owner is
dropped. Assert exactly one native destroy call, including the path where the
client handle is consumed before its devices. Include a
forgotten-client/loader-lease check only as a regression of the existing
ownership contract; do not claim a real CPU/GPU/TPU backend from the fixture.

## Concrete next-worker files and exclusions

Expected ownership is limited to:

- `jaxlib/pjrt_client.rs`: exact function-pointer types, records, slot binder,
  shared client/device owners, metadata copying, and output validation.
- `jaxlib/tests/pjrt_client_test.rs`: ABI probes, call/error-order tests,
  ownership and lifetime tests.
- `jaxlib/native/tests/pjrt_client.c`: pinned-header fixture callbacks and
  layout exports.

`jaxlib/pjrt_loader.rs` should change only if the existing strong lease cannot
be retained by the client/device design. `Cargo.toml`, backend selection,
plugin registry, XLA/IFRT adapters, buffers, memories, compilation, and graph
state are outside this assignment.

## Unresolved boundaries

- The callback-error-factory null/abort policy remains the existing user
  question recorded by the client-create review. This contract does not select
  a policy.
- The 64-bit values above are expected facts for the current Windows target;
  a target-specific C probe is required before claiming another ABI.
- No approved native plugin artifact or platform is present in this workspace.
  Fixture success validates ABI and ownership paths only, not backend
  execution.
- The exact public naming/clone surface for the shared owner remains an
  implementation detail for the next worker. The ownership invariant is
  settled: device handles retain the shared client owner, and native destroy
  happens once at the final owner. Do not substitute a borrowed-only device,
  raw pointer, or `'static` lifetime extension.

