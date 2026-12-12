# PJRT client create and destroy contract research

Status: source-bounded contract research. The ABI layout, callback protocols,
option lifetimes, and native ownership boundary are established below. The
client-operation implementation is intentionally blocked on the two explicit
error-path ownership questions in [open decisions](#open-decisions); this
document does not choose a retry or leak-handling policy.

## Source authority and wrapper boundary

The declaration authority is the unchanged pinned
`jaxlib/native/xla/pjrt/c/pjrt_c_api.h`, OpenXLA revision
`97b8433b3ed82b78b742f751d2c7f510e5d78d25`. The JAX reference is commit
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`.

The source-defined Python path is orchestration only:

- `jaxlib/xla_client.py:137-166` exposes `make_c_api_client`, defaults a
  missing options mapping to an empty mapping, and forwards plugin name,
  options, distributed client, transfer factory, and two boolean policies to
  `_xla.get_c_api_client`.
- `jax/_src/xla_bridge.py:568-606` initializes the native plugin if the native
  registry says it is not initialized, merges callable/user options with JAX
  configuration options, and passes distributed key-value state when present.
- `xla/jaxlib/jax.cc:550-590` releases the Python GIL, obtains the native
  registered API, creates a native key-value store for distributed operation,
  calls `xla::GetCApiClient`, and wraps the returned native client in IFRT.

The Rust slice is the lower-level direct PJRT operation after native plugin
registration/initialization. It must not reproduce the registry, plugin name
lookup, IFRT wrapper, transfer server, device sorting, or Python config
orchestration. Those are separate Rust layers. It must preserve the native
client algorithms and call the C table directly; no CPython, nanobind, or
external NumPy dependency is involved.

## API table slots and exact records

The append-only `PJRT_Api` order after the already-covered plugin attributes
slot is five event callbacks, then `PJRT_Client_Create`, then
`PJRT_Client_Destroy`:

```text
error destroy       40
error message       48
error get code      56
plugin initialize   64
plugin attributes   72
event destroy       80
event is ready      88
event error         96
event await        104
event on ready     112
client create      120   .. 128
client destroy     128   .. 136
```

These are the verified 64-bit C offsets; a future fixture must export
`offsetof`/`PJRT_STRUCT_SIZE` probes and the Rust binding must derive them from
`offset_of!`/`size_of!`, never assume a padded `PJRT_Api` size. A create/destroy
slot binder reads only the two target slots and the existing three error slots,
but its stronger unsafe contract must cover physical readability through byte
136 and exact non-unwinding callback signatures. A reported table size alone
does not prove that memory or function pointers are readable/callable.

The pinned argument records have these end-of-last-field sizes on the same
target:

| Record | Last field | Exact size |
| --- | --- | ---: |
| `PJRT_Client_Create_Args` | `kv_try_get_user_arg` | 88 |
| `PJRT_Client_Destroy_Args` | `client` | 24 |
| `PJRT_KeyValueGetCallback_Args` | `value_deleter_callback` | 80 |
| `PJRT_KeyValueTryGetCallback_Args` | `value_deleter_callback` | 72 |
| `PJRT_KeyValuePutCallback_Args` | `user_arg` | 64 |

All argument records must set their exact struct size, null extension pointer,
and every input/output field explicitly. In particular, a Rust caller must
zero all callback pointers, user arguments, and `client` before the foreign
create call when no provider is supplied. The pinned C++ wrapper leaves some
optional fields uninitialized when no key-value store is present; that source
pattern is not a safe Rust construction contract.

## Create options and `PJRT_NamedValue` ownership

`create_options` is a borrowed array of the same five-tag
`PJRT_NamedValue` records used by plugin attributes. Names, strings, and
int64-list elements are explicit-length; scalar int64, float, and bool values
have `value_size == 1`. The Rust caller owns the record array and every backing
name/string/list allocation through the complete `PJRT_Client_Create` call.
No returned client may retain those pointers unless the native plugin
explicitly copies them before returning. A safe Rust builder must keep the
backing storage stable while raw records point into it; it must not move or
reallocate the storage during the call.

The source conversion helper
`xla/pjrt/c/pjrt_c_api_helpers.cc:407-455` copies a C++ map into a temporary
record vector whose pointers refer to the caller's map strings and values.
`xla/pjrt/cpu/pjrt_c_api_cpu_internal.cc:50-95` consumes those records during
the call, recognizes the CPU options `cpu_device_count: int64`,
`asynchronous: bool`, and `process_id: int64`, validates names/types, and
copies them into CPU client options. Unknown or mismatched options become a
native error. This is evidence for the ABI and lifetime only, not a platform
selection or a universal option schema; plugin-specific options remain native
behavior.

For zero options, the binding should pass a null record pointer and zero count.
For nonzero options, it must validate non-null/aligned record storage, each
record's known prefix and tag before reading its active union member, checked
record-stride arithmetic, and all name/string/list ranges. The operation must
not construct references into an untrusted foreign record array.

## Key-value callback ABI and ownership

The header defines three optional, synchronous callbacks. The native C++
adapter in `xla/pjrt/c/pjrt_c_api_helpers.cc:711-828` is the source evidence
for their exact protocol:

### Get

`PJRT_KeyValueGetCallback` receives a borrowed key and a timeout in integer
milliseconds. It calls the supplied `callback_error` factory on failure. On
success it returns a newly allocated byte value, its explicit length, and a
value-deleter callback. The native caller copies the bytes and then invokes the
deleter exactly once (`pjrt_c_api_wrapper_impl.cc:448-468`). The callback
provider must not free the returned value before the callback returns and must
not free a callback-created `PJRT_Error*`; the native caller owns conversion
and destruction of that error through the same PJRT API.

### Try-get

`PJRT_KeyValueTryGetCallback` has the same borrowed key, output buffer, and
deleter protocol but no timeout. The C++ store's `TryGet` returns its native
not-found status immediately. It also copies and invokes the deleter exactly
once on success (`pjrt_c_api_wrapper_impl.cc:471-490`).

### Put

`PJRT_KeyValuePutCallback` receives borrowed key and value bytes valid only for
the callback duration, plus the callback-error factory and user argument. The
native adapter forwards them directly to `KeyValueStoreInterface::Set` and
does not retain them (`pjrt_c_api_wrapper_impl.cc:501-519`).

The header explicitly requires the get, try-get, and put callbacks to be
thread-safe; get is blocking. The callback user arguments must remain valid for
every callback that the native client can make. The source adapter stores the
three function objects, their C trampolines, and the shared key-value store in
one `PJRT_KeyValueCallbackData`; the header comment requires that whole object
to live as long as the C callbacks may be called
(`xla/pjrt/c/pjrt_c_api_helpers.h:189-224`). A Rust client owner must therefore
retain callback state from the successful create call through completion of
client destroy, and keep each C trampoline's function-pointer storage stable.
Callbacks must catch Rust panics and must never unwind across C. Callback
execution is synchronous in this source path; asynchronous key-value access is
not provided by the C++ adapter (`AsyncGet` returns unimplemented).

The value-deleter ABI has only `char* value`, with no length or user argument.
The Rust implementation must therefore use one explicit allocator/deleter pair
for callback-produced values (for example, an internal allocation header that
lets the static deleter recover the allocation layout). It must never return a
Rust `Vec` pointer to a native `delete[]` deleter or assume that a plugin will
free Rust-owned memory. This is an implementation-owned allocator detail, not
a new dependency or a native algorithm rewrite.

## Native client result and destruction

`PJRT_Client_Create` returns a nullable PJRT error and writes `client` on
success. A successful result must have a non-null client before Rust creates an
owned handle; null success output is a malformed native result. The C++ CPU
implementation constructs a native `PjRtClient`, wraps it with
`CreateWrapperClient`, and writes `args->client` only after all construction
steps succeed (`pjrt_c_api_cpu_internal.cc:92-95`). Its failure path returns a
native error from `PJRT_ASSIGN_OR_RETURN` before writing the output.

The returned opaque client is owned by the caller and must be destroyed through
`PJRT_Client_Destroy`; the wrapper implementation explicitly deletes the
client (`pjrt_c_api_wrapper_impl.cc:629-635`), and the source deleter creates a
24-byte destroy record and calls the slot once
(`pjrt/c/pjrt_c_api_helpers.cc:73-82`). Rust must tie the client handle to the
loader/API owner, keep it non-`Send`/non-`Sync` unless a later native contract
proves otherwise, and close/destroy the client before unloading the DSO. Device
and memory handles returned by later operations are borrowed from this client
and are outside this slice.

The native wrapper's client class retains the key-value callback state as a
member and owns the C client with an API-specific deleter
(`xla/pjrt/c_api_client/pjrt_c_api_client.h:597-600`). A Rust owner must keep
equivalent callback state alive through the final destroy call, including a
destroy call that reports an error.

## Open decisions

Two source gaps must be resolved before implementation chooses an error-path
ownership policy:

1. The pinned `WrapClientAroundCApi` source initializes only the common create
   fields, calls `PJRT_Client_Create`, and immediately returns a non-null error
   (`xla/pjrt/c_api_client/pjrt_c_api_client.cc:5115-5143`). It does not inspect
   or destroy a non-null `args.client` if a plugin returns both a client and an
   error. The header does not guarantee that `client` is null on error. Root
   must choose either: (A) require/validate null-on-error and report a native
   contract violation, or (B) adopt and destroy a non-null client through the
   same API before returning the primary error. B is leak-safe but differs from
   the pinned wrapper's observable behavior.
2. The header says `PJRT_Client_Destroy` shuts down and frees the client but
   does not say whether a non-null error leaves the handle consumed or retryable.
   The pinned `MakeClientDeleter` calls it once and treats an error as fatal
   (`xla/pjrt/c/pjrt_c_api_helpers.cc:73-82`); the CPU wrapper always deletes
   and returns null. Root must choose either: (A) consume once and return the
   owned error with no automatic retry, matching the source wrapper's call
   pattern, or (B) retain the handle for explicit retry, which requires a
   native guarantee that failed destroy preserves ownership.

Until these choices are answered, no Rust client wrapper may claim safe
failure cleanup or retry semantics. The create/destroy callbacks, table slots,
argument sizes, option backing storage, and key-value callback lifetime are
otherwise bounded by this document.

## Bounded next implementation assignment

After root resolves the two decisions, the smallest implementation slice is:

- bind only `PJRT_Client_Create` and `PJRT_Client_Destroy` plus the existing
  error callbacks, with a stronger table-readability/callability contract
  through byte 136;
- expose one explicit create operation that accepts owned/stable
  `PJRT_NamedValue` backing storage and an optional concrete key-value callback
  provider, initializes every field, makes exactly one foreign call, validates
  the output pointer, and converts/destroys the returned error through the same
  API;
- expose one destroy operation with the selected consume/retry policy, keeping
  callback state and the DSO owner alive until the call's documented end; and
- add a real C fixture with ABI probes, all five option kinds, callback get/
  try-get/put/deleter/error paths, callback-state lifetime through destroy,
  successful client ownership, null success output, create error with and
  without a client output, destroy error, short/null slots, and unload only
  after client destruction.

This assignment does not select a backend/platform, create a fake client,
reimplement CPU/GPU algorithms, or advance client/device graph nodes before
the implementation and fixture evidence exists.
