# Review: SourceMap JSON compatibility fix round 2

Candidate reviewed: `c3ea29304add4ccc85b03e0325cf72356db70df2` in
`work/sourcemap-json-compat`, against JAX 0.12.1 at
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`. Scope was limited to the three
round-1 findings and regression coverage for the original four JSON findings.

## Result

No actionable findings remain in this bounded slice.

- `JsonParser::number` restores the start position when a sign is not followed
  by a valid integer prefix. Bare `-`, `-.1`, and `-e1` now report the CPython
  scanner position in top-level, object, and nested-array contexts.
- `python_repr_json_string` decodes valid UTF-16 surrogate pairs to Unicode
  scalars while retaining lone surrogates as escapes. It derives quote choice
  from the complete decoded character stream and correctly handles mixed
  surrogate/pair keys, quote characters, and nested objects.
- `JsonObject::snapshot` now returns exact `JsonString` keys. The public
  snapshot regression distinguishes a lone U+D800 key from U+FFFD while
  preserving insertion order and duplicate replacement behavior.
- The original fixes remain intact: exact integer/binary64 numeric comparison
  across `JsonValue` and `SourceMapValue` arms, source `bytes(..., encoding=
  "ascii")` TypeError behavior and field-ordering, malformed valid-prefix
  scanner behavior, Unicode-codepoint diagnostics, and UTF-16 duplicate-key
  handling.

## Checks

- `cargo test --test sourcemap_json_test --test sourcemap_test -- --nocapture`:
  14 + 18 passed.
- `cargo clippy --test sourcemap_json_test --test sourcemap_test -- -D warnings`:
  passed.
- `cargo fmt --all -- --check` and `git diff --check`: passed.
- Changed API callers were searched; the exact-key `JsonObject::snapshot`
  return type has no unupdated production callers in the indexed source.

No source, Cargo, graph, index, or native files were changed by this review;
no commit or push was made. Broader SourceMap provider/native and exact
shortest-float-repr frontiers remain outside this bounded review.
