# PJRT dynamic-loader review

Status: bounded loader review findings resolved; full native interop remains
active. This review covers `jaxlib/pjrt_loader.rs`, its tests, and the C ABI
fixtures only. It does not claim a real PJRT backend or engine.

## Resolved safety and ownership findings

- `PjrtApiLoader::load` is now `unsafe`. Its `SAFETY` contract requires a
  trusted library with the exact non-unwinding pinned
  `GetPjrtApi() -> *const PJRT_Api` C ABI, initialized/readable aligned scalar
  prefix fields, and a table lifetime tied to the library handle.
- `LibraryHandle` is the sole release owner, including construction failures,
  and has a best-effort `Drop`. Explicit `close(&mut self)` retains ownership
  on failure for caller retry and clears the handle only after successful
  unload; no redundant loader-level release or double-close is performed.
- `PjrtApi` exposes only a raw pointer tied to the loader borrow plus copied
  metadata. It provides no unbounded foreign reference and no `Send`/`Sync`
  implementation. `api()` rejects a closed owner, while copied metadata
  remains readable.

## Native diagnostics and path fidelity

- POSIX `dlsym` clears `dlerror` before lookup, reads it immediately after,
  and copies the diagnostic before any later loader call.
- Windows captures `GetLastError` immediately after failed
  `GetProcAddress`/`FreeLibrary` calls.
- Errors retain owned `PathBuf` values. POSIX paths use `OsStrExt::as_bytes`;
  Windows paths use lossless `encode_wide`, reject interior UTF-16 NULs, and
  append exactly one terminator. No lossy path conversion is used for loader
  calls or error identity.

## Closed native fixture gate

The four Windows fixture tests (covering five C fixtures: valid, null,
missing-symbol, wrong-major, and undersized-table) require `CC` to be explicitly configured and
require `CC -dumpmachine` to report `x86_64-w64-mingw32`; missing compiler,
failed setup, wrong target, or failed compilation is a test failure, never a
skip. The current gate command uses:

```powershell
$env:CC = 'C:/tools/msys64/mingw64/bin/x86_64-w64-mingw32-gcc.exe'
cargo test -p jaxlib
```

Each test creates a unique output directory under the workspace `target/`,
checks its canonical path remains inside that target root, explicitly unloads
or drops the library, removes each fixture file, and removes only that exact
output directory. Success, missing-symbol, wrong-major, and undersized-table
paths therefore all assert observable Windows unloadability. Unix runtime
execution was not claimed or exercised on this Windows host.

An additional unit regression opens a real fixture DLL, injects a private
failure without releasing the OS handle, verifies ownership remains, retries
the real close successfully, and verifies the unloaded file is reclaimable.
It also verifies that a failed close still permits a view, while a successful
close returns `HandleClosed` and cannot produce a new raw API view.

These are ABI-loader fixtures, not a PJRT engine or backend. No real plugin,
client, device, buffer, executable, or operation compatibility is claimed.

