# PJRT ABI prefix implementation review

Review date: 2026-12-11.

Scope: the bounded PJRT C API version/table-prefix adapter in
`jaxlib/pjrt_c_api.rs`, its focused ABI tests, and the unchanged pinned C
header/layout probe. This review does not treat the prefix as a complete PJRT
table and does not review a plugin loader or backend implementation.

## Findings

### P1 — The raw-pointer safety contract does not explicitly require initialized fields

- Location: `jaxlib/pjrt_c_api.rs:230-240`, `validate_api_ptr`.
- Trigger: a caller provides an aligned, readable address whose outer and
  nested `struct_size` words are initialized, but leaves the nested
  `extension_start` (or another field in the copied `PJRT_Api_Version`) as
  `MaybeUninit`. The current safety text requires readability and C layout but
  does not explicitly require the bytes/fields read by the function to be
  initialized.
- Consequence: `ptr::read` copies the whole `PJRT_Api_Version` at line 262,
  including `extension_start`, before only its initialized major/minor values
  are used. Reading an uninitialized pointer/scalar is undefined behavior even
  though no Rust reference is formed. A caller following the documented
  “readable”/size conditions could therefore miss a required unsafe
  precondition.
- Suggested fix: state in the `# Safety` contract that the first word is
  initialized and readable, and—when the reported sizes cover them—the full
  known `PJRT_Api` prefix and nested `PJRT_Api_Version` fields copied by the
  function are initialized, valid values in the pinned C representation, and
  remain so for the call. Keep the existing alignment, physical readability,
  layout, and lifetime requirements. Alternatively, read only the required
  scalar fields and document initialization for those exact fields.

No other actionable ABI or pointer-safety defect was found in this bounded
slice. The adapter models a `repr(C)` full `PJRT_Api_Version` record while
intentionally modeling only the `PJRT_Api` prefix through
`pjrt_api_version`; it does not claim that `size_of::<PJRT_Api>()` is the full
C table. Both prefix constants use offset-of-last-field plus field size, as
required by `PJRT_STRUCT_SIZE`.

The byte validator checks the physical first-word and known-prefix bounds
before each slice, checks the outer reported size before reading the nested
record, and checks the nested version size before reading major/minor. A
reported size larger than the copied prefix is accepted without requiring
unknown extension bytes, and a newer minor is retained only as metadata for
the known prefix. Negative components and incompatible major versions are
rejected. The raw-pointer adapter uses `addr_of!`/field `ptr::read` rather
than forming a borrowed reference to a foreign table, and its error enum owns
only scalar values; it adds no unsafe `Send`/`Sync` implementation.

## Pinned source and layout evidence

- Upstream JAX checkout: `f89b64d60e936e8612f15d8d5dd0c0003d5007fb`.
- Pinned XLA header revision: `97b8433b3ed82b78b742f751d2c7f510e5d78d25`.
- Vendored header: `jaxlib/native/xla/pjrt/c/pjrt_c_api.h`.
- Header SHA-256: `8c54c8e030ea88fcba627dd83286e09edbc65aaa34f7aced36da51a48fe83328`.

The real C probe was compiled from the unchanged header using
`C:\tools\msys64\mingw64\bin\x86_64-w64-mingw32-gcc.exe` (MinGW-w64 GCC
15.2.0), not a bundled compiler lacking its `cc1` component. Compile status
was 0 (447 ms) and probe status was 0 (40 ms) on the current Windows host.
Its output was:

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

The Rust tests independently match the relevant 64-bit C values: version
record size/prefix 24, API prefix 40, alignment 8, version offset 16, and
major/minor 0/118. The C `sizeof(PJRT_Api)` value 1144 is intentionally not
used as the Rust prefix type's size.

## Verification and evidence limits

- `cargo test -p jaxlib`: **9 focused tests passed** (plus zero unit/doc
  tests).
- `cargo clippy -p jaxlib --tests -- -D warnings`: **passed**.
- `cargo fmt --manifest-path jaxlib/Cargo.toml -- --check`: **passed**.
- Real C layout probe: **compiled and executed successfully**, as recorded
  above.

The connected GitNexus service currently exposes neither the project
`rust-jax` index nor the pinned upstream `jax` index (only unrelated
repositories were listed). Per the repository review policy, no graph refresh,
index mutation, or graph-based caller/completeness claim was made. Direct
source, header, and focused executable checks are the evidence for this
review.

The probe is a header/layout check only. It is not a PJRT plugin, does not
resolve a dynamic library, and does not create a client/device/buffer or
exercise a backend. Native loader/plugin/backend execution, complete function
pointer coverage, owned PJRT errors, and async cleanup remain active under the
native PJRT bootstrap contract.

No production, Cargo, graph, or index files were changed by this review.
