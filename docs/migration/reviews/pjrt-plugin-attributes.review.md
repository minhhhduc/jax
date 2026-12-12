# PJRT plugin-attributes review

Review date: 2026-12-12.

Status: bounded acceptance; no actionable P1/P2 defect found in commit
`9626f5a15533d5ae0c6979ba9503ef2d61c3a01d` for the declared Windows
`x86_64-w64-mingw32` target. This review covers the added attributes ABI
adapter, its real C fixture, and its focused tests. It does not claim a real
PJRT backend, client, device, buffer, compiler, or Unix runtime.

## Findings

No P1/P2 implementation finding remains in the reviewed slice.

The adapter uses the pinned append-only table ordering: the attributes slot is
read at offset 72 and requires bytes through offset 80 on the verified 64-bit
ABI. `plugin_attributes_api` checks the slot extent before reading the
function pointer and delegates the three error slots to the independently
guarded error transport. The returned view copies callbacks, retains the
loader/API borrow markers, and uses `PhantomData<*mut ()>` so it makes no
`Send`/`Sync` claim. Its safety contract correctly leaves physical foreign
readability and callback callability as caller obligations and requires native
initialization to have succeeded before `attributes()` is called; it does not
invent a per-loader registry or initialization flag.

`PJRT_Plugin_Attributes_Args` has the exact 32-byte end-of-last-field size,
null extension pointer, and zero output fields. `PJRT_NamedValue` is modeled
with the pinned 56-byte stride, raw signed `i32` tag, and a union whose bool
member is a raw byte. Each record's `struct_size` is checked before later
fields are read. Unknown tags are reported with their raw value without
reading an inactive union member; scalar sizes must be one; bool bytes other
than 0/1 are rejected. Names, strings, and invalid UTF-8/NUL bytes are copied
as explicit-length `Vec<u8>` values, and int64 lists are copied as owned
`Vec<i64>` values.

The checked-region path separately handles null/non-null zero-length values,
alignment, `usize` count/stride multiplication, pointer-address addition,
`isize` bounds, and fallible allocation before constructing slices or reading
array elements. Native errors use the existing API callbacks and conversion
RAII; the focused error test confirms one destruction for the returned error.
Results own all copied data and remain usable after the loader is explicitly
closed.

## Evidence and checks

- Authority: `jaxlib/native/xla/pjrt/c/pjrt_c_api.h`, pinned XLA revision
  `97b8433b3ed82b78b742f751d2c7f510e5d78d25`; the C source content matches
  the header used by the accepted ABI-prefix review. The branch working copy
  is CRLF-normalized, so its filesystem hash differs from the prior LF hash;
  no header content diff exists.
- The actual C fixture is compiled and loaded through the Windows OS loader
  with `CC=C:\tools\msys64\mingw64\bin\x86_64-w64-mingw32-gcc.exe` and
  `PATH` prefixed by `C:\tools\msys64\mingw64\bin;C:\tools\msys64`.
- `cargo test -p jaxlib --test pjrt_plugin_attributes_test -- --nocapture`:
  **6 passed**, including the C offset/end/argument/record probes, all five
  value kinds, copied-result use after unload, one native error and destroy
  count, malformed records, unknown raw tag, zero-count null output, short
  table, and null slot.
- `cargo test -p jaxlib -- --nocapture`: **35 tests passed** across the
  loader, ABI-prefix, error, plugin-initialize, and plugin-attributes suites;
  **3 compile-fail doc tests passed**. The full command was run with the
  configured compiler and had no skipped Windows tests.
- `cargo clippy -p jaxlib --lib --tests -- -D warnings`: passed.
- `cargo fmt --manifest-path jaxlib/Cargo.toml -- --check`: passed.

## Residual scope and limitations

The fixture intentionally omits a native initialization state transition; the
caller-precondition is documented and the operation remains a low-level
adapter. The positive fixture does not prove a real plugin registry's
initialize-before-attributes policy. The focused tests also do not force every
theoretical misaligned, pointer-wrap, or allocation-failure branch through a
real DSO, although the checked arithmetic and alignment branches are present
and the oversized length modes exercise overflow rejection. Short/null slot
construction returns before the attributes callback; the current fixture's
counter is asserted for the normal/error/zero-count paths, while the
constructor-only short/null cases rely on that source ordering rather than a
dedicated callback counter assertion.

The repository's current source callers/wrappers (including the upstream
`xla_client` Python-facing path) remain outside this low-level Rust slice and
must stay active for the full Python-free wrapper migration. No Python,
nanobind, NumPy dependency, fake backend, or native algorithm rewrite was
introduced.

The configured GitNexus Rust index excludes worktrees and does not contain
this branch's new files; no fresh branch graph claim or graph mutation is made
here. Existing accepted ABI-prefix, loader, and error-transport reviews are
used only as adjacent evidence. No production, Cargo, native fixture, graph,
index, or Git metadata files were changed by this review.
