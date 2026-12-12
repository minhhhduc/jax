# PJRT ABI prefix implementation review

Status: bounded implementation delivered; full native interop remains active.

## Source and scope

- Pinned XLA source: `xla/pjrt/c/pjrt_c_api.h` at
  `97b8433b3ed82b78b742f751d2c7f510e5d78d25`.
- Vendored reference header:
  `jaxlib/native/xla/pjrt/c/pjrt_c_api.h`.
- Header SHA-256: `8c54c8e030ea88fcba627dd83286e09edbc65aaa34f7aced36da51a48fe83328`.
- Implemented Rust prefix: `PJRT_Api` through `pjrt_api_version`, including
  the exact `PJRT_STRUCT_SIZE`-derived prefix constants.

The crate does not load a plugin, expose function pointers, construct a client,
or provide a default/fake backend. Unknown minor-version extensions are accepted
only as an opaque larger table; no field beyond the known prefix is read.

## Safety and error behavior

`validate_api_prefix_bytes` validates a copied native-endian prefix without
foreign dereferences. `validate_api_ptr` is the only raw-pointer entrypoint and
documents caller guarantees for alignment, readability, C layout, and lifetime.
It copies scalar version data into an owned `ValidatedApiPrefix`; it does not
retain a reference to the foreign table and adds no `Send`/`Sync` implementation.

Validation rejects null/misaligned pointers, truncated prefixes, undersized
reported tables (including the embedded version record), negative versions,
and incompatible major versions. Both outer and nested `struct_size` values
are checked before their covered fields are read. A newer minor is usable
through the known prefix only.

## Verification

`cargo test --manifest-path jaxlib/Cargo.toml` covers truncated bytes, reported
size coverage, unknown/newer minor values, version failures, Rust layout, and
the raw-pointer path. `pjrt_abi_layout_probe.c` is an actual C harness that
prints `sizeof`, alignment, offsets, and `PJRT_STRUCT_SIZE` values from the
unchanged pinned header. On the current Windows target it compiled and ran
with MinGW-w64 GCC 15.2.0 (`x86_64-w64-mingw32`), reporting `api.size=1144`,
`api.align=8`, `api.version.offset=16`, `api.prefix.size=40`,
`version.size=24`, `version.prefix.size=24`, and the 0/118 constants. The Rust
prefix metadata matches the C `api.prefix.size`, offsets, alignment, and
version values; the full C size is intentionally larger because later function
pointers are not modeled yet. This is a layout check only; it does not prove
that a PJRT plugin or backend can be loaded or exercised.

