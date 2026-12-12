# PJRT dynamic-loader fix round-2 review

Status: one lifetime finding remains. The final ownership revision now has a
single `LibraryHandle` release owner and correct retry state, but the public
loader can still manufacture a view after successful close.

## Finding

### P1 — `api()` remains callable after the DSO has been successfully closed

`jaxlib/pjrt_loader.rs:195-207,220-222` clears `LibraryHandle::raw` after a
successful `close(&mut self)`, but `PjrtApiLoader::api()` only reads the stored
`api` pointer and does not check whether the library is still open. Thus:

```text
let mut loader = unsafe { PjrtApiLoader::load(trusted_path) }?;
loader.close()?;
let stale = loader.api(); // safe today, points into an unloaded DSO
```

The existing compile-fail example correctly proves that a *pre-existing* view
prevents a mutable close (`cannot borrow loader as mutable because it is also
borrowed as immutable`), but it does not cover constructing a new view after
close. A future audited operation using `stale.as_ptr()` would dereference
unloaded code/data. Make `api()` fail when the handle is closed (for example,
return `Result<PjrtApi<'_>, PjrtLoaderError>` and check `raw.is_some()`), or
use a closed typestate that cannot call `api()`. Add a source-level test for
the post-close state; a successful close must never yield a usable live view.

## Ownership and prior-finding verification

- `PjrtApiLoader` no longer implements `Drop`; `LibraryHandle` is the sole
  release owner (`jaxlib/pjrt_loader.rs:225-229,379-383`). A successful close
  clears the handle only after the platform release succeeds. A failed release
  retains the valid raw handle so a caller can retry, and `Drop` performs one
  final attempt only if it remains open. No hidden outer/field double retry
  remains.
- The private `close_with` test uses a real compiled fixture DSO and its real
  OS handle. Its injected closure fails once without freeing the OS handle;
  the subsequent actual platform close succeeds, and removing the DLL proves
  unload. The test does not fabricate an invalid OS handle.
- `load` remains `unsafe` with the trusted-native exact C ABI, no-unwind,
  initialized/readable scalar-prefix, alignment, table/DSO-lifetime contract.
  The API view borrow prevents close while a view is used, and the doc test
  demonstrates the actual mutable-borrow compiler error.
- Mandatory `CC` and `-dumpmachine == x86_64-w64-mingw32` checks remain
  fail-closed. Loader fixture tests are `#[cfg(windows)]`, so Unix does not
  unconditionally require the Windows compiler. Windows UTF-16/Unix byte
  paths, original `PathBuf` errors, immediate `GetLastError`, and POSIX
  `dlerror` clear/copy handling remain intact. Fixture cleanup remains
  canonicalized, target-contained, exact-file removal with no ignored delete.

## Checks and evidence

The native checks used:

```text
CC=C:/tools/msys64/mingw64/bin/x86_64-w64-mingw32-gcc.exe
PATH=C:/tools/msys64/mingw64/bin;C:/tools/msys64;...
```

Results on the current Windows GNU host, with zero skipped tests:

- `cargo test -p jaxlib -- --nocapture`: 1 ownership unit test, 10 ABI-prefix
  tests, and 4 real Windows loader tests passed.
- The loader tests compiled and loaded the valid, missing-symbol, wrong-major,
  short-table, and null-API C fixtures, then asserted DLL cleanup.
- `cargo test -p jaxlib --doc -- --nocapture`: 1 compile-fail borrow test
  passed; rustc reported the expected `E0502` mutable-close/borrow conflict.
- `cargo clippy -p jaxlib --tests -- -D warnings` passed.
- `cargo fmt --all -- --check` passed.

This remains loader-prefix evidence only, not proof of a real PJRT backend,
client, device, buffer, executable, compilation, execution, or backend
compatibility. Unix runtime was not exercised on this Windows host. The
connected GitNexus registry has no `rust-jax` repository; no graph/index
refresh or mutation was performed. No production, Cargo, native algorithm,
`/jax/`, graph, or index files were changed by this review.
