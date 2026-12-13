# PJRT client create implementation report

This report records the bounded Rust implementation on the pinned PJRT C ABI
and its integration with the existing loader/error/attribute surfaces.

## Fixed source policies

- `PJRT_Client_Create` converts and returns a native error before inspecting
  `args.client`, matching `WrapClientAroundCApi`. A non-null output alongside
  that error is deliberately not adopted or destroyed.
- `PJRT_Client_Destroy` is called once. A non-null native error is converted and
  destroyed; it terminates the process only when its converted status is not
  OK, matching `MakeClientDeleter`/`LogFatalIfPjrtError`. No retry policy is
  exposed.
- Successful clients retain callback state and an `Rc`-backed loader lease.
  Temporary API views remain non-owning weak views for compatibility; loader
  close refuses active client leases, and loader drop cannot unmap a DSO held
  by a forgotten client.
- `PjrtKeyValueError::new` is fallible and accepts only the pinned non-OK
  callback codes `1..=16`. It rejects code `0` and all out-of-range values,
  preserving their original code/message diagnostics. The pinned C++
  `StatusToPjRtError` returns a null success pointer for an OK status, so a
  Rust provider cannot represent `Err` with the success code. This validation
  is separate from the selected native callback-factory policy: a null
  callback pointer, null function slot, or null factory result emits a
  diagnostic and terminates the process rather than returning false success.

## Implemented surface

`jaxlib/pjrt_client.rs` binds the verified 64-bit slots 120 and 128 through
byte 136, uses exact 88/24-byte argument records, encodes all five named-value
tags with stable owned backing, and provides a thread-safe key-value provider.
Get/try-get/put callbacks validate known prefixes, catch panics, preserve
nonzero raw codes and message bytes, and return values through a header-based allocator
whose deleter is invoked by native code exactly once per successful value.

The C fixture covers every exported ABI offset/size probe, all option kinds,
null create-options for zero inputs, empty values, callback success/error paths
for get/try-get/put, non-null code-OK pointer diagnostics, and fail-closed malformed
callback-error materialization. It also covers non-null error output ignored on
create failure, null success output, short-table and both operation-slot
validation, callback-state retention through destroy, exact deleter counts, and
fatal destroy errors with a fixture marker in a child process. The test verifies
active-lease close refusal and calls an original fixture symbol after loader
drop from a forgotten-client child.

The user-selected Windows CPU target and process-termination policy for
malformed callback-error factories are recorded in the primary native
architecture. No backend artifact, platform runtime, registry, Python,
NumPy, Cargo dependency, graph, or index behavior was added.
