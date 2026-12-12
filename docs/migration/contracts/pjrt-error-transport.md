# PJRT error transport contract

Status: source-verified, implementation-ready error-boundary contract. This
document covers only the three core PJRT error operations and their API-table
ABI. It does not select a backend, client, device, compiler, loader platform,
or native artifact, and it does not claim that a PJRT engine is available.

## Evidence and authority

The declaration authority is the pinned XLA revision
[`97b8433b3ed82b78b742f751d2c7f510e5d78d25`](https://github.com/openxla/xla/tree/97b8433b3ed82b78b742f751d2c7f510e5d78d25), specifically
[`xla/pjrt/c/pjrt_c_api.h`](https://github.com/openxla/xla/blob/97b8433b3ed82b78b742f751d2c7f510e5d78d25/xla/pjrt/c/pjrt_c_api.h#L122-L220).
The unchanged local copy is
[`jaxlib/native/xla/pjrt/c/pjrt_c_api.h`](../../../jaxlib/native/xla/pjrt/c/pjrt_c_api.h#L122).
The implementation and ownership evidence is the pinned
[`pjrt_c_api_wrapper_impl.cc`](https://github.com/openxla/xla/blob/97b8433b3ed82b78b742f751d2c7f510e5d78d25/xla/pjrt/c/pjrt_c_api_wrapper_impl.cc#L509-L551)
and status conversion helper
[`pjrt_c_api_status_utils.cc`](https://github.com/openxla/xla/blob/97b8433b3ed82b78b742f751d2c7f510e5d78d25/xla/pjrt/c/pjrt_c_api_status_utils.cc#L31-L234).

The layout probe
[`target/.degraph/pjrt_error_layout_probe.c`](../../../target/.degraph/pjrt_error_layout_probe.c)
was compiled read-only with
`C:/tools/msys64/mingw64/bin/x86_64-w64-mingw32-gcc.exe -std=c11` for the
current 64-bit MinGW target. Its output is ABI evidence for that target only;
it is not a PJRT backend fixture.

## Exact C declarations

The header defines an opaque `PJRT_Error` and these exact operations:

```c
typedef void PJRT_Error_Destroy(PJRT_Error_Destroy_Args* args);
typedef void PJRT_Error_Message(PJRT_Error_Message_Args* args);
typedef PJRT_Error* PJRT_Error_GetCode(PJRT_Error_GetCode_Args* args);
```

The corresponding API-table fields are function pointers in this order:

```c
PJRT_Error_Destroy* PJRT_Error_Destroy;
PJRT_Error_Message* PJRT_Error_Message;
PJRT_Error_GetCode* PJRT_Error_GetCode;
```

`PJRT_Error_Destroy` and `PJRT_Error_Message` return `void`. They do not
return a secondary `PJRT_Error*`. `PJRT_Error_GetCode` returns a nullable
`PJRT_Error*`: null means the code was written successfully; non-null is a
new, separately owned error describing failure to query the primary code.

The argument records are exactly:

```c
struct PJRT_Error_Destroy_Args {
  size_t struct_size;
  PJRT_Extension_Base* extension_start;
  PJRT_Error* error;
};

struct PJRT_Error_Message_Args {
  size_t struct_size;
  PJRT_Extension_Base* extension_start;
  const PJRT_Error* error;
  const char* message;  // out; borrowed from error
  size_t message_size;  // out
};

struct PJRT_Error_GetCode_Args {
  size_t struct_size;
  PJRT_Extension_Base* extension_start;
  const PJRT_Error* error;
  PJRT_Error_Code code;  // out
};
```

`PJRT_Error_Code` is a C enum with these required native values:

| Native name | Value |
| --- | ---: |
| `PJRT_Error_Code_OK` | 0 |
| `PJRT_Error_Code_CANCELLED` | 1 |
| `PJRT_Error_Code_UNKNOWN` | 2 |
| `PJRT_Error_Code_INVALID_ARGUMENT` | 3 |
| `PJRT_Error_Code_DEADLINE_EXCEEDED` | 4 |
| `PJRT_Error_Code_NOT_FOUND` | 5 |
| `PJRT_Error_Code_ALREADY_EXISTS` | 6 |
| `PJRT_Error_Code_PERMISSION_DENIED` | 7 |
| `PJRT_Error_Code_RESOURCE_EXHAUSTED` | 8 |
| `PJRT_Error_Code_FAILED_PRECONDITION` | 9 |
| `PJRT_Error_Code_ABORTED` | 10 |
| `PJRT_Error_Code_OUT_OF_RANGE` | 11 |
| `PJRT_Error_Code_UNIMPLEMENTED` | 12 |
| `PJRT_Error_Code_INTERNAL` | 13 |
| `PJRT_Error_Code_UNAVAILABLE` | 14 |
| `PJRT_Error_Code_DATA_LOSS` | 15 |
| `PJRT_Error_Code_UNAUTHENTICATED` | 16 |

Rust must not use a closed Rust enum as the FFI storage for this field. The
C enum is 4 bytes on the pinned MinGW ABI, and a producer can return an
unknown integer. Bind the field as a C-compatible 32-bit raw value (or a
transparent raw-code newtype), then map known values for presentation while
retaining the original integer for `Unknown(raw)`.

## Layout and `struct_size`

`PJRT_STRUCT_SIZE(T, last)` is
`offsetof(T, last) + sizeof(((T*)0)->last)`, not `sizeof(T)`. On the probed
64-bit MinGW target:

| Record/field | Offset | C `sizeof` | `PJRT_STRUCT_SIZE` |
| --- | ---: | ---: | ---: |
| `PJRT_Error_Destroy_Args.error` | 16 | 24 | 24 |
| `PJRT_Error_Message_Args.error` | 16 | 40 | - |
| `PJRT_Error_Message_Args.message` | 24 | 40 | - |
| `PJRT_Error_Message_Args.message_size` | 32 | 40 | 40 |
| `PJRT_Error_GetCode_Args.error` | 16 | 32 | - |
| `PJRT_Error_GetCode_Args.code` | 24 | 32 | 28 |
| `PJRT_Error_FunctionTable.destroy` | 24 | 56 | - |
| `PJRT_Error_FunctionTable.message` | 32 | 56 | - |
| `PJRT_Error_FunctionTable.get_code` | 40 | 56 | - |
| `PJRT_Error_FunctionTable.for_each_payload` | 48 | 56 | 56 |
| `PJRT_Error.vtable` | 0 | 8 | 8 |

The `GetCode` trap is intentional: initialize a C-layout argument record but
set `struct_size` to **28**, not Rust/C `size_of::<PJRT_Error_GetCode_Args>()`
of 32. The trailing four bytes are alignment padding and are not part of the
declared prefix. The other two constants are 24 and 40.

The API table starts with the 40-byte known version prefix. The three error
slots are:

| API slot | Field offset | Coverage end (`offset + pointer size`) |
| --- | ---: | ---: |
| `PJRT_Error_Destroy` | 40 | 48 |
| `PJRT_Error_Message` | 48 | 56 |
| `PJRT_Error_GetCode` | 56 | 64 |

Therefore a table must report `api.struct_size >= 64` before all three slots
are read. Check each end offset independently for a compatibility error rather
than reading a later slot from an older table. Every covered slot must be
non-null. Never use the C `sizeof(PJRT_Api)` (1144 bytes in this probe) as the
minimum: the table is append-only and `struct_size` is the negotiated extent.

The complete `PJRT_Error_FunctionTable` is useful evidence about native error
objects but is not a reason to bypass the API slots. Its `destroy`, `message`,
and `get_code` callbacks are exactly:

```c
void (*destroy)(PJRT_Error* error);
void (*message)(const PJRT_Error* error, const char** message,
                size_t* message_size);
PJRT_Error_Code (*get_code)(const PJRT_Error* error);
void (*for_each_payload)(const PJRT_Error* error,
                         PJRT_Error_PayloadVisitor visitor, void* user_arg);
```

Callers must still use the API table that owns the error for destruction.

## Ownership and call ordering

The header states that the implementation allocates returned errors and the
caller is always responsible for `PJRT_Error_Destroy`. The pinned XLA helper
implements the same rule with a custom deleter whose API pointer must outlive
the error. The Rust obligations are:

1. A null result from any PJRT operation is success. A non-null result is
   immediately wrapped in an RAII guard tied to the exact `PjrtErrorApi` that
   returned it.
2. Only that same API table/library may destroy the raw pointer. Do not call
   Rust `free`, C `free`, a vtable callback from another plugin, or a second
   API table. `PJRT_Error_Destroy` accepts null, but the guard should normally
   hold only non-null ownership.
3. Copy message bytes while the primary error is alive. The pointer returned
   by `PJRT_Error_Message` is borrowed from `error`; it is not NUL-terminated
   by this contract and must be copied by its explicit byte length before the
   guard drops.
4. Query the code while the primary error is alive. If `GetCode` returns a
   secondary error, that secondary is independently owned and must be
   destroyed through the same API table. Cleanup must not call the full error
   conversion recursively: capture at most its message as a diagnostic,
   destroy it directly, and preserve the primary message and any previously
   captured primary details.
5. Error destruction is `void`; `Drop` cannot report a cleanup error. The
   trusted native contract must prevent C++ exceptions or Rust panics from
   crossing any C ABI call.

The pinned wrapper confirms these details: `PJRT_Error_Destroy` checks the
argument prefix and calls the error vtable destructor when the error is
non-null; `PJRT_Error_Message` returns the borrowed pointer/length; and
`PJRT_Error_GetCode` writes the code and returns null on success. The wrapper
does not null-check the primary error before dereferencing it for Message or
GetCode, so Rust must reject a null primary before those calls.

## Message validation

After `PJRT_Error_Message`, interpret `(message, message_size)` as follows:

- `(NULL, 0)` is a valid empty message and becomes an empty `Vec<u8>`.
- `(non-null, 0)` is also an empty message; do not read the pointer.
- `(NULL, non-zero)` is malformed native output. Record an owned diagnostic
  and still destroy the primary error; never construct a Rust slice from it.
- For a non-null pointer with non-zero length, reject lengths greater than
  `isize::MAX` (and any impossible pointer-plus-length range) before
  `slice::from_raw_parts`/copy. This prevents Rust allocation/slice overflow
  from turning malformed native output into undefined behavior.
- Preserve arbitrary bytes. UTF-8 conversion, if later exposed in Display,
  must be lossy or fallible without changing the stored bytes.

## Safe binding over the current loader

`jaxlib/pjrt_c_api.rs` currently validates and copies only the known API
prefix. `PjrtApi` in `jaxlib/pjrt_loader.rs` retains a raw pointer tied to a
borrow of `PjrtApiLoader`, and deliberately does not model later function
pointers. Prefix validation alone does **not** prove that bytes through offset
64 are readable or that function pointers are callable.

The next adapter should therefore expose an operation shaped like
`unsafe fn error_api<'owner>(api: &'owner PjrtApi<'owner>) -> Result<PjrtErrorApi<'owner>, ...>`.
Its safety precondition must be explicit and stronger than the prefix-only
validator: the foreign table is aligned, remains readable through byte 64 for
the borrow, and each covered slot has exactly the pinned non-unwinding C
function signature and remains callable while the loader library is loaded.
The constructor may then use the copied `reported_size` metadata for the
per-slot end checks, read only the three slots, reject null pointers, and copy
the function pointers into `PjrtErrorApi<'owner>`.

`PjrtErrorApi<'owner>` must retain a lifetime marker tied to the loader/API
borrow and a non-`Send`/non-`Sync` marker until thread safety is established.
`PjrtOwnedError<'owner>` must retain the same API guard in its type/lifetime;
its `Drop` calls only the captured `PJRT_Error_Destroy` with a zero extension
pointer and `struct_size = 24`. `from_raw` must remain unsafe and only accept
a pointer returned by one of these exact API calls, not an arbitrary foreign
address. Closing/unloading the loader must remain borrow-incompatible with any
live API view or owned error.

If the loader is later strengthened globally, the stronger contract must say
that every consumed table prefix is physically readable and callable, not just
that its reported `struct_size` is large. Do not silently treat a large,
untrusted size word as proof of allocation. No change to the existing loader
is made by this contract.

## Minimal Rust-owned representation and conversion algorithm

Keep this boundary small and native-specific; do not introduce a generic VM or
framework. A minimal owned value is:

```text
NativePjrtError {
    code: Known(code) | Unknown(raw_i32) | Unavailable(secondary_diagnostic),
    message: Vec<u8>,
    message_diagnostic: optional owned malformed-output detail,
    code_diagnostic: optional owned secondary-error detail,
}
```

The conversion sequence is:

1. On a non-null primary result, take ownership into a same-API RAII guard.
2. Call Message and copy/validate its bytes first.
3. Call GetCode with a fully initialized `PJRT_Error_GetCode_Args` and the
   28-byte native prefix constant.
4. If it returns null, map the raw code to known/unknown without rejecting an
   unknown integer. If it returns a secondary error, take a second same-API
   guard, copy only its message (using the same bounds checks), destroy it
   directly, and mark the primary code unavailable. Never recurse into a
   second GetCode query.
5. Return the owned primary value; its guard then destroys the primary exactly
   once. Any malformed message or secondary diagnostic remains owned Rust data.

This ordering guarantees that a failed code query cannot erase the primary
message and that a malicious chain of secondary GetCode errors cannot cause a
recursive conversion loop.

## C fixture verification contract

Future tests should add a small C DSO fixture under the test output directory,
compiled against the pinned header and explicitly identified as an ABI/error
fixture-not a PJRT backend. The fixture should use its own `malloc`/`free`
allocator and counters, and expose a static API table with only the three error
slots needed by the test. Required observations are:

- a real fixture-allocated primary error is converted and its destructor count
  is exactly one;
- message getter bytes are still valid before destroy and are unchanged after
  copying;
- `(NULL, 0)`, `(non-null, 0)`, null-with-positive-length, and an oversized
  non-null length exercise the validation path, with destruction still exactly
  once;
- an unknown raw code (for example `1234`) survives conversion unchanged;
- GetCode can return a separately allocated secondary error, and both primary
  and secondary destructor counts are exactly one without recursive queries;
- calling Destroy with null is harmless; and
- table-size guards reject each missing/short slot before any function pointer
  read or call.

The fixture must not create a client, device, buffer, executable, or backend,
and no default/fake native error library is permitted. A real linked PJRT
plugin/backend remains a separate pending platform gate.

## Unresolved questions for the root implementation

1. Should the stronger readable-through-offset-64/callable-slot precondition
   be added only to an unsafe `error_api` adapter, or should the loader's
   general unsafe load contract be revised for all future consumed table
   prefixes? The current prefix-only loader must not be assumed sufficient.
2. Which public Rust error type will carry raw PJRT code, exact message bytes,
   malformed-output diagnostics, and a failed GetCode secondary while fitting
   the existing crate error conventions? No generic framework or new
   dependency is selected here.
3. Should the adapter expose the secondary diagnostic bytes separately or fold
   them into one display string? The primary code/message must remain
   independently inspectable either way.

