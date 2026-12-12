# PJRT plugin initialization contract

Status: source-verified, implementation-ready next operation after the PJRT
error transport slice. This document does not select a backend, platform,
artifact, loader policy, or native implementation. It is preparation for a
real Rust-to-native call, not evidence that a PJRT engine is available.

## Authority and native lifetime

The declaration authority is the unchanged pinned
`jaxlib/native/xla/pjrt/c/pjrt_c_api.h`, from OpenXLA commit
`97b8433b3ed82b78b742f751d2c7f510e5d78d25` (JAX `MODULE.bazel` XLA override).
The header defines `PJRT_Plugin_Initialize`, its argument record, and the
append-only `PJRT_Api` table. The pinned CPU entrypoint declarations in
`xla/pjrt/c/pjrt_c_api_cpu.h` and `pjrt_c_api_cpu.cc` state that
`GetPjrtApi()` returns a process-lifetime table without transferring ownership;
the Rust loader must therefore retain the dynamic-library owner and never copy
or free the returned table.

This operation remains inside the existing trusted unsafe loader contract:
`GetPjrtApi` has the exact C ABI, no panic or C++ exception crosses the call,
and the API table's initialized scalar prefix is readable for the owner
lifetime. The current loader validates only that scalar prefix; it does not
prove that any later API-table slot is present, initialized, callable, or safe
to invoke. No `Send`/`Sync` claim is added.

## Versioned API slot and exact coverage

The pinned `PJRT_Api` fields are ordered:

1. `PJRT_Error_Destroy`
2. `PJRT_Error_Message`
3. `PJRT_Error_GetCode`
4. `PJRT_Plugin_Initialize`
5. `PJRT_Plugin_Attributes`

`PJRT_Plugin_Initialize` is therefore the first operation after the three
error-transport slots. Its field is usable only when the reported outer table
size covers:

```text
offsetof(PJRT_Api, PJRT_Plugin_Initialize)
  + sizeof(PJRT_Api::PJRT_Plugin_Initialize)
```

On the verified current `x86_64-w64-mingw32` C layout this is `72` bytes
(outer prefix through `pjrt_api_version` is `40`; the first three function
pointers occupy offsets 40, 48, and 56; initialization is at offset 64 and
ends at 72). The Rust adapter must use the C-derived offset/size metadata, not
a blind padded `sizeof(PJRT_Api)` assumption. A newer minor version is usable
only through this covered known field.

The API version record and all three error argument records retain independent
struct-size guards. On the verified 64-bit layout:

| Record | Last known field | Exact `PJRT_STRUCT_SIZE` |
| --- | --- | ---: |
| `PJRT_Plugin_Initialize_Args` | `extension_start` | 16 |
| `PJRT_Error_Destroy_Args` | `error` | 24 |
| `PJRT_Error_Message_Args` | `message_size` | 40 |
| `PJRT_Error_GetCode_Args` | `code` | 28 |

These are end-of-last-field values, not necessarily padded `sizeof` values.
The implementation must initialize every argument record's exact constant,
set `extension_start` to null, and zero all output fields before the foreign
call where the C contract requires caller initialization.

The initialization operation needs a separate stronger unsafe slot-bind
adapter. Before reading or calling the initialization function pointer, that
adapter must establish:

- non-null/aligned API pointer and readable outer `struct_size`;
- outer size covering the version record;
- nested version size covering `major_version` and `minor_version`;
- nonnegative compatible major and accepted minor policy; and
- outer size covering all three error slots and `PJRT_Plugin_Initialize`.

No function pointer beyond initialization is read. Opaque extension chains are
not traversed.

The slot-bind adapter's safety contract must additionally require that the
covered `PJRT_Error_*` and `PJRT_Plugin_Initialize` function-pointer fields
are initialized, readable, and have their exact pinned C signatures and
non-unwinding behavior. It must retain the same dynamic-library owner while
the pointers are callable. Passing a prefix-validated `PJRT_Api` from the
loader alone is insufficient proof of these stronger conditions.

## Call ordering and error ownership

The first supported operation sequence is:

1. Load and validate `GetPjrtApi` through the existing owner.
2. Verify coverage for `PJRT_Error_Destroy`, `PJRT_Error_Message`,
   `PJRT_Error_GetCode`, and `PJRT_Plugin_Initialize`.
3. Construct `PJRT_Plugin_Initialize_Args` with its exact struct size and null
   extension pointer.
4. Call `PJRT_Plugin_Initialize` through the stronger slot-bind adapter.
5. If it returns a non-null `PJRT_Error*`, copy the code and message through
   the error transport while the error is alive, then call
   `PJRT_Error_Destroy` exactly once. Return an owned Rust error and do not
   proceed to attributes, clients, or any other PJRT operation.
6. Treat a null error as successful initialization. The subsequent full native
   flow may then inspect `PJRT_Plugin_Attributes` or create a client, subject
   to their own slot, argument, and ownership contracts.

The error message pointer is borrowed from the foreign error lifetime and must
be copied before destruction. Cleanup errors from error transport calls must
also be converted to owned Rust errors and never cross Rust unwinding. A
partially initialized plugin has no Rust fallback and receives no automatic
retry; an explicit retry remains possible when the native registry reports
that initialization did not succeed.

## Source-defined wrapper and native state semantics

The JAX wrapper does not define initialization as one-time-per-Rust-loader.
In the pinned `jaxlib/xla_client.py:122-134`,
`pjrt_plugin_initialized(plugin_name)` queries the native registry and
`initialize_pjrt_plugin(plugin_name)` delegates to the native implementation.
The pinned `jax/_src/xla_bridge.py:582` path calls initialization only when
that registry query is false before client creation; plugin-module discovery
at `xla_bridge.py:473-523` separately invokes each discovered module's
registration `initialize()` function.

The pinned OpenXLA `xla/pjrt/pjrt_api.cc` implementation is the authority for
the native state transition: registration uses canonical lowercase device
types; successful initialization is marked initialized only after the native
call succeeds; a previously successful initialization is rejected; and a
failed initialization remains retryable by an explicit later call. The
initialized flag belongs to the registered native device/API entry, not to a
Rust loader object or merely to a DSO handle; multiple Rust owners of the same
DSO must therefore defer to that native registry state.

The compatibility policy is also native: `ENABLE_PJRT_COMPATIBILITY` enabled by
default accepts the same major with a compatible minor at least 29, while
disabled mode requires the exact pinned major/minor (0/118).

Therefore the low-level Rust operation must not invent a per-loader global
singleton or permanently mark failure as initialized. It must preserve the
native registry/compatibility behavior through an eventual thin binding. A
direct Rust call that only invokes one API table is not equivalent to the
full `initialize_pjrt_plugin` wrapper or to the native registry.

## Required real-fixture verification

The next implementation slice must add real C ABI fixtures compiled with the
configured target compiler, not Rust-only mocks:

- a fixture whose initializer returns null and records one successful call;
- a fixture whose initializer returns an owned error with a valid error vtable,
  message, code, and destroy path;
- truncated/undersized API-table cases proving no initialization pointer is
  read outside the declared prefix; and
- a repeated-initialization case proving the Rust adapter does not add an
  automatic retry, while an explicit retry remains possible after failure;
- a per-registry/device-type case documenting that multiple Rust owners do not
  redefine the native registry's successful-initialization rule.

Tests must run through the actual OS loader while the dynamic-library owner is
alive, copy error data before destruction, and assert fixture unload after both
success and initialization failure. These fixtures verify ABI ordering,
struct-size guards, error ownership, and cleanup only; they are not a real
PJRT backend or plugin artifact smoke test. Client, device, buffer, compile,
execute, backend compatibility, and a complete `initialize_pjrt_plugin`/native
registry binding remain separate scope in the full port.

