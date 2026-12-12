# PJRT dynamic-loader fix round-3 review

Status: bounded acceptance; no actionable loader ownership or lifetime finding
remains for the declared Windows x86_64 target. This review covers the final
`jaxlib/pjrt_loader.rs`, `jaxlib/lib.rs`, `jaxlib/tests/pjrt_loader_test.rs`,
and native C fixtures. It does not claim PJRT backend compatibility.

## Acceptance evidence

- `PjrtApiLoader::load` remains `unsafe` and documents the trusted native
  library, exact pinned `unsafe extern "C"` entry point, no Rust panic/C++
  exception unwind, initialized/readable scalar prefix, alignment, and DSO
  lifetime requirements.
- `PjrtApiLoader::api()` now returns `Result<PjrtApi<'_>, PjrtLoaderError>`.
  It permits a borrowed view while a failed close retains the live handle, and
  returns `HandleClosed` after successful close. Copied metadata remains
  available. The old-view/mutable-close conflict is enforced by the actual
  borrow checker, not a runtime convention.
- `PjrtApiLoader` has no `Drop`; `LibraryHandle` is the sole release owner.
  `close_with` retains the raw handle on a failed platform release and clears
  it only after success. `LibraryHandle::Drop` makes one final best-effort
  attempt only when the handle is still open; no nested two/three-attempt drop
  path remains.
- The private state test loads a real compiled C fixture and real OS handle,
  injects a failure closure without freeing the OS handle, verifies ownership
  and view retention, then performs the actual platform retry. It verifies
  successful release by deleting the DLL and checks `api()` returns
  `HandleClosed`; it does not use a fabricated invalid native handle.
- The compile-fail doc test uses `loader.api().unwrap()`, then mutable
  `loader.close()`, then the view. Rust emits the expected `E0502` error
  (`cannot borrow loader as mutable because it is also borrowed as immutable`),
  proving the relevant view lifetime constraint.
- Mandatory `CC` and `-dumpmachine == x86_64-w64-mingw32` checks remain
  fail-closed. Loader integration tests are Windows-gated, so Unix does not
  unconditionally require the Windows compiler. Windows UTF-16 and Unix raw
  `OsStr` paths, original `PathBuf` errors, immediate `GetLastError`, and the
  POSIX `dlerror` clear/copy protocol remain present. Fixture cleanup remains
  canonicalized, target-contained, exact-file removal with no ignored delete.

## Checks

The configured native environment was:

```text
CC=C:\tools\msys64\mingw64\bin\x86_64-w64-mingw32-gcc.exe
PATH=C:\tools\msys64\mingw64\bin;C:\tools\msys64;...
```

Focused execution completed with zero skipped tests:

- `cargo test -p jaxlib -- --nocapture`: 1 ownership unit test, 10 ABI-prefix
  tests, and 4 native Windows loader tests passed.
- The four loader tests compiled/loaded the valid, missing-symbol, wrong-major,
  short-table, and null-API fixtures and asserted DLL cleanup.
- `cargo test -p jaxlib --doc -- --nocapture`: 1 compile-fail test passed; the
  expected `E0502` diagnostic was observed.
- `cargo clippy -p jaxlib --tests -- -D warnings` passed.
- `cargo fmt --all -- --check` passed.

Residual scope: the C fixtures expose only static PJRT prefix tables. No real
plugin initialization, PJRT error table, client/device/buffer/executable,
compile/execute operation, backend artifact, or Unix runtime was exercised.
The connected GitNexus registry has no `rust-jax` repository; no graph/index
refresh or mutation was performed. No production, Cargo, native algorithm,
`/jax/`, graph, or index files were changed by this review.
