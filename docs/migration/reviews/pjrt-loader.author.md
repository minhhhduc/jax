# PJRT dynamic loader implementation review

Status: bounded loader implementation delivered; native backend compatibility
and full PJRT operation interop remain active.

The unsafe loader opens a caller-provided trusted library path, resolves
exactly `GetPjrtApi`, calls it once, validates the existing version/table
prefix, and retains the dynamic-library handle for the lifetime of the
borrowed API view. Its safety contract requires the exact C ABI, no unwinding,
initialized/readable aligned scalar fields, and a live table through unload.
It has no default plugin, backend choice, operation calls, buffer handling,
compiler integration, or Python dependency.

Windows uses `LoadLibraryW`, `GetProcAddress`, and `FreeLibrary` with a
Unicode path and explicit interior-NUL rejection. Unix uses `dlopen`,
`dlsym`, and `dlclose` with `RTLD_NOW | RTLD_LOCAL`. Cleanup is fallible via
`PjrtApiLoader::close(&mut self)`; `LibraryHandle::Drop` is the sole
best-effort release owner, and failed explicit close retains ownership for
caller retry. No `Send`/`Sync` implementation or unbounded foreign Rust
reference is provided.

After successful close, `api()` rejects new views with `HandleClosed`; metadata
copied before close remains usable. Failed close preserves both retry ownership
and the ability to borrow a view until successful close.

The C fixtures under `jaxlib/native/tests` are ABI loader fixtures only:
valid prefix, null API, wrong major, undersized table, and missing symbol. On the current
Windows target they are compiled and loaded through explicitly configured
MinGW-w64 GCC 15.2.0 (`x86_64-w64-mingw32`) loader path. Missing compiler or
failed setup fails the gate. These tests do not constitute a
real PJRT engine/backend smoke test; no native PJRT artifact is present.

