# Sourcemap contract

Baseline: `jax/jax/_src/sourcemap.py`, JAX 0.12.1 (`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`).

The Rust slice preserves TC39 Base64-VLQ behavior with `num_bigint::BigInt`
fields, including negative values and values beyond fixed-width integer
ranges. `Segment` is a vector of fields; valid source-map segments have one,
four, or five fields. `MappingsGenerator` accepts absolute indices and stores
relative encoded segments exactly as the Python builder does.

`SourceMap` uses `Vec<Option<String>>` for `sourcesContent` because the pinned
fixture and JSON format allow `null`. `from_json`/`to_json` use `serde_json`
with the `arbitrary_precision` feature so the version field is parsed and
emitted as an exact JSON number; no hand-written JSON parser or serializer is
allowed. The integration owner must add the direct dependency and wire
`pub mod sourcemap;` in `src/_src/mod.rs`.

Rust returns `Result` for truncated/invalid VLQ, non-ASCII mappings, invalid
JSON shape, and builder calls before `new_group` or with invalid segment field
counts. Python's `StopIteration`/assertion failures are therefore represented
as explicit source-map errors while valid bytes and mappings remain identical.

Named checks are in `tests/sourcemap_test.rs`: arbitrary VLQ round trips,
one/four/five-field segment bytes, expected generator output
`A,AAAC;;AACDE`, JSON round trip with null source contents, invalid input, and
function-like macro parity.
