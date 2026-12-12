# PJRT ABI prefix P1 fix re-review

Review date: 2026-12-11.

Scope: the frozen round-1 fix to `jaxlib/pjrt_c_api.rs` and its prefix tests.
The separate loader files/tests are reported only as adjacent workspace
evidence; this review does not accept them as proof of a real PJRT plugin or
backend.

## Finding status

The prior P1 is fixed. No remaining actionable ABI or unsafe-boundary defects
were found in the bounded prefix slice.

`validate_api_ptr` now reads the outer `struct_size`, checks the outer reported
size, reads the nested version `struct_size`, checks the nested reported size,
and only then reads the initialized `major_version` and `minor_version`
scalars. It no longer copies the complete `PJRT_Api_Version`, so it does not
read the unused extension pointer or padding from foreign memory. The updated
`# Safety` contract explicitly requires the four scalar fields actually read
to be initialized, aligned, physically readable, and live for the call, while
correctly stating that extension pointers and padding need not be initialized.
The new `MaybeUninit<PJRT_Api>` regression test initializes only those four
scalars and passes, demonstrating that no invalid Rust pointer value is
constructed or copied.

The outer and nested guards remain ordered before the fields they protect.
`validate_api_prefix_bytes` still checks physical first-word/known-prefix
bounds before slicing, accepts a reported size larger than the copied known
prefix without reading unknown extensions, rejects negative components and
incompatible major versions, and accepts newer minors only as metadata for the
known prefix. The adapter retains no foreign reference, pointer, or lifetime;
`PjrtAbiError` owns only scalar data and has no unsafe `Send`/`Sync` impl.

The Rust model remains intentionally bounded: `PJRT_Api_Version` is the full
`repr(C)` version record, while `PJRT_Api` stops at `pjrt_api_version` and does
not claim the full later-function-pointer table. Its constants continue to use
offset-of-last-field plus field size, matching `PJRT_STRUCT_SIZE`.

## Pinned source and C layout evidence

- JAX checkout: `f89b64d60e936e8612f15d8d5dd0c0003d5007fb`.
- XLA header revision: `97b8433b3ed82b78b742f751d2c7f510e5d78d25`.
- Header: `jaxlib/native/xla/pjrt/c/pjrt_c_api.h`.
- Header SHA-256: `8c54c8e030ea88fcba627dd83286e09edbc65aaa34f7aced36da51a48fe83328`.

The unchanged C probe was compiled with the actual MinGW-w64 compiler
`C:\tools\msys64\mingw64\bin\x86_64-w64-mingw32-gcc.exe` (GCC 15.2.0),
not a bundled compiler missing `cc1`. The reproducible PowerShell invocation
from the workspace root was:

```powershell
$cc = 'C:\tools\msys64\mingw64\bin\x86_64-w64-mingw32-gcc.exe'
$probe = 'jaxlib/native/xla/pjrt/c/pjrt_abi_layout_probe.c'
$out = 'C:\Users\Admin\AppData\Local\Temp\rust-jax-pjrt-probe-repro.exe'
& $cc --version
& $cc -std=c11 -O0 -I jaxlib/native/xla/pjrt/c $probe -o $out
& $out
```

The compiler exists at that absolute path and printed
`x86_64-w64-mingw32-gcc.exe (Rev14, Built by MSYS2 project) 15.2.0`.
The child process had these relevant `PATH` entries:
`C:\tools\msys64\mingw64\bin` and `C:\tools\msys64`; `CC` and `CFLAGS`
were unset. Compilation exited 0 in 401 ms and the probe exited 0 in 43 ms.
It reported:

```text
api.size=1144
api.align=8
api.version.offset=16
api.prefix.size=40
version.size=24
version.align=8
version.minor.offset=20
version.prefix.size=24
api.major=0
api.minor=118
```

These match the Rust prefix metadata and the pinned header. The full C table
size of 1144 is intentionally not modeled as the Rust prefix type size.

## Verification

- `cargo test -p jaxlib --test pjrt_abi_test`: **10 passed**.
- `cargo clippy -p jaxlib --test pjrt_abi_test -- -D warnings`:
  **passed**.
- `cargo fmt --manifest-path jaxlib/Cargo.toml -- --check`: **passed**.
- `cargo test -p jaxlib`: **10 prefix tests + 4 loader tests passed**;
  unit/doc tests also passed; **0 tests skipped** in that run.
- `cargo clippy -p jaxlib --tests -- -D warnings`: **passed**.
- The real C layout probe compiled and executed successfully as recorded
  above.

The loader tests use local C fixtures and therefore do not establish that a
real PJRT plugin/backend artifact can be loaded, initialized, or exercised.
The successful C command above is the actual pinned-header layout probe, not
one of those fixtures; it performs no plugin/backend call.
No plugin, client, device, buffer, complete function-pointer table, or native
backend execution is claimed here. The connected GitNexus service still did
not expose the project `rust-jax` or pinned upstream `jax` index during the
initial review; no graph refresh, graph mutation, or graph-based completeness
claim was made.

Only this review artifact was added by the re-review. No production, Cargo,
graph, or index files were changed by it.
