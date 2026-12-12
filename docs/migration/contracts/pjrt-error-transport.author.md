# PJRT error transport implementation report

Status: implemented and focused native checks passing on the configured
64-bit MinGW Windows target.

## Contract mapping

- `jaxlib/pjrt_error.rs` defines the three pinned C argument records and
  exact `struct_size` constants (24, 40, and 28 bytes). The GetCode record
  intentionally uses 28 rather than its 32-byte Rust size.
- `error_api` is the stronger, operation-specific unsafe adapter. It borrows
  `PjrtApi`, independently checks the reported end offset for Destroy,
  Message, and GetCode, rejects each null covered slot before use, and copies
  callbacks into a non-`Send`/non-`Sync` lifetime-bound view. The loader's
  general prefix contract was not changed.
- `PjrtOwnedError` is an unsafe, same-API RAII guard. Drop invokes only the
  captured Destroy callback once with a null extension pointer and the 24-byte
  prefix. `convert_result` treats a null PJRT operation result as success;
  `convert_raw` handles non-null ownership.
- Message bytes are copied by explicit size, preserving NULs and invalid UTF-8.
  Null-with-positive-length, over-`isize::MAX`, and pointer-range-overflow
  output is retained as an owned diagnostic without forming a slice.
- GetCode maps all pinned values to `PjrtKnownErrorCode` and retains unknown
  raw `i32` values. A returned secondary error is message-copied and directly
  destroyed through the same API, without recursive GetCode; its bytes and
  malformed-message diagnostic remain in `code_diagnostic` separately from
  the primary code/message. If copying that secondary message cannot allocate,
  the allocation failure is retained as an owned secondary diagnostic instead
  of erasing the already-copied primary details; both errors are still
  destroyed exactly once.
- `native/tests/pjrt_error_transport.c` is a real DSO fixture compiled against
  the unchanged pinned header. It allocates errors with its own allocator,
  exposes destruction counters, and creates no client, device, buffer,
  executable, or backend.

## Verification

With `CC=C:\\tools\\msys64\\mingw64\\bin\\x86_64-w64-mingw32-gcc.exe`:

- `cargo test -p jaxlib --test pjrt_error_test`: 9 passed.
- `cargo clippy -p jaxlib --test pjrt_error_test -- -D warnings`: passed.
- `cargo clippy -p jaxlib --lib --tests -- -D warnings`: passed.
- `cargo test -p jaxlib --doc`: passed, including the loader-borrow
  compile-fail check.
- Scoped `rustfmt --edition 2024` for the owned Rust files: passed.
- A workspace-wide `cargo fmt --all -- --check` remains blocked by an
  unrelated concurrent formatting diff in `tests/util_test.rs`; no unrelated
  file was changed here.
- The fixture also compiles directly with `-std=c11 -Wall -Wextra -Werror`.

The tests cover exact arbitrary message bytes, all known and unknown raw codes,
null-success, malformed/null/oversized/pointer-overflow output, secondary
code-query ownership, allocation-failure preservation, and primary/secondary
destruction counts. The source checkout's global Rust GitNexus index remains
stale; no graph or index was refreshed or changed.

## Resolved questions

1. The stronger readable-through-byte-64/callable-slot condition is confined
   to the unsafe `error_api` adapter. The existing loader remains prefix-only.
2. `NativePjrtError` and `NativePjrtErrorCode` are the small native-specific
   owned representations. They add no dependency or generic error framework.
3. Secondary diagnostics are exposed separately through `code_diagnostic`,
   while primary code/message and message diagnostics remain independently
   inspectable.

The adapter still requires its caller to uphold the documented native ABI,
non-unwinding callback, readable-table, and exact-pointer ownership contract;
it does not claim that an arbitrary untrusted DLL is safe.
