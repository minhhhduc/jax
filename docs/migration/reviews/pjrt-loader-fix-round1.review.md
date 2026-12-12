# PJRT dynamic-loader fix round-1 review

Status: one ownership finding remains. The earlier safe-FFI, fixture-gating,
path-fidelity, native-diagnostic, and unload-proof findings are fixed for the
declared Windows x86_64 target. This review covers the frozen changes in
`jaxlib/pjrt_loader.rs`, `jaxlib/lib.rs`, `jaxlib/tests/pjrt_loader_test.rs`,
and `jaxlib/native/tests/*.c`.

## Finding

### P1 — a failed explicit close can attempt release three times

`jaxlib/pjrt_loader.rs:220-227,399-402` has two nested best-effort owners.
`PjrtApiLoader::close(self)` first calls `LibraryHandle::close`; if that fails,
the consumed `PjrtApiLoader` is dropped and calls `self.library.close()` again,
then the `LibraryHandle` field is dropped and its `Drop` calls `close()` a third
time. The raw handle is deliberately retained after each failed call, so this
is not merely a no-op: a close implementation that reports failure after
changing native state could receive a repeated release and violate the
no-double-close contract.

Use one drop owner (remove the nested `LibraryHandle` `Drop`, or have the outer
drop delegate exclusively to the field), and define exactly one retry policy
after an explicit close error. Preserve the raw handle until a successful
close, then clear it; ensure every path remains panic-free.

## Prior findings verified fixed

- `PjrtApiLoader::load` is now `unsafe` and documents the trusted native
  library, exact pinned `unsafe extern "C"` ABI, no Rust panic/C++ exception
  unwind, initialized/readable scalar prefix, alignment, and DSO/table
  lifetime requirements (`jaxlib/pjrt_loader.rs:154-193`).
- `LibraryHandle` owns the DSO; the API view carries a loader borrow and no
  `Clone`/`Copy`/`Send`/`Sync` promise. The `close` compile-fail example proves
  that using `view` after moving `loader` into `close()` is rejected with
  `cannot move out of loader because it is borrowed` (the actual borrow
  constraint, not a runtime assertion).
- Fixture setup requires `CC`, probes `CC -dumpmachine`, requires
  `x86_64-w64-mingw32`, and fails on directory/compiler errors rather than
  returning a green skip. The fixture tests are `#[cfg(windows)]`, so Unix
  builds do not unconditionally require a Windows compiler; the declared
  supported native test target is the current Windows x86_64 host.
- Windows uses `OsStrExt::encode_wide`, rejects interior UTF-16 NULs, calls
  `LoadLibraryW` with one terminator, and retains the original `PathBuf` in
  errors. Unix passes checked `OsStrExt` bytes and also retains the original
  path. `GetProcAddress` captures `GetLastError` immediately on null; POSIX
  lookup clears `dlerror`, calls `dlsym`, and copies the diagnostic immediately.
- Error/ABI/null-symbol/short-prefix failure paths drop the owner and are
  tested by deleting every compiled fixture file. Cleanup canonicalizes the
  exact temporary directory, proves it is contained by `target`, removes only
  its direct files, and removes that exact directory; no ignored recursive
  deletion remains. All five fixtures carry an Apache-2.0 SPDX header and use
  the pinned local OpenXLA PJRT header.

## Checks and evidence

The configured command used for the native run was:

```text
CC=C:/tools/msys64/mingw64/bin/x86_64-w64-mingw32-gcc.exe
PATH=C:/tools/msys64/mingw64/bin;C:/tools/msys64;...
```

`cargo test -p jaxlib --test pjrt_loader_test -- --nocapture` passed all 4
Windows loader tests. Each test compiled the valid, missing-symbol, wrong-major,
short-table, and null-API fixtures with that compiler and exercised the real
Windows loader; cleanup assertions removed the produced DLLs. `cargo test -p
jaxlib` passed 10 ABI-prefix tests and 4 loader tests. The doc-test compile-fail
borrow check passed (1 test). `cargo clippy -p jaxlib --tests -- -D warnings`
and `cargo fmt --all -- --check` passed.

This is still not a real PJRT backend proof: the fixtures only expose static
prefix tables and do not implement plugin initialization, errors, clients,
devices, buffers, executables, compilation, execution, or backend behavior.
Unix loader runtime was not exercised on this Windows host. The connected
GitNexus registry has no `rust-jax` repository, and this review did not refresh
or mutate graph/index data; evidence is source- and test-based.

No production, Cargo, native algorithm, `/jax/`, graph, or index files were
changed by this review.
