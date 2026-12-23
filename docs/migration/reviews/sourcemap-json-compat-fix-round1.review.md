# Review: SourceMap JSON compatibility fix round 1

Candidate reviewed: `8db20e9c6bb3dd4506dfe9a02cb2568578df8d31`
(`work/sourcemap-json-compat`), with the original JSON implementation at
`96ecfad2a231e53a0327b24d313c3385f8becdba` and fixes `afcf896` and `8db20e9`.
The pinned reference is JAX 0.12.1 at
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`; the relevant source is
`jax/_src/sourcemap.py:47-67, 150-156`. CPython's scanner contract was checked
against the pinned `json.scanner` number regex and decoder phase behavior. No
Python runtime or oracle was used.

## Findings

### P1 - a leading minus is consumed before the scanner failure position

Location: `src/_src/sourcemap.rs:1297-1310`.

`JsonParser::number` calls `take_byte(b'-')` before checking that a digit
follows. For an input such as
`{"version":-,"sources":[],"sourcesContent":[],"names":[],"mappings":""}`
or a nested `[-]`, the candidate reports `Expecting value` at the byte/code
point after `-` (`char 12` for the first example). CPython's `NUMBER_RE` does
not match a bare sign; its scanner raises `StopIteration` at the original
index, so the decoder reports `Expecting value` at the position of `-`
(`char 11` in the first example). The same phase/position mismatch occurs for
`-.1`, `-e1`, and other sign-prefixed tokens that have no valid numeric prefix.

This remains in the claimed "same valid prefix as CPython's scanner" behavior
and is distinct from the fixed `1.`, `1e`, and leading-zero cases. Check for a
valid integer prefix before advancing past the sign, or restore the parser
position before returning this failure; add top-level, object, and nested-array
position regressions.

### P1 - mixed lone-surrogate and valid-pair keys have non-CPython repr

Location: `src/_src/sourcemap.rs:1052-1084`.

`python_repr_json_string` switches to a bespoke "lone surrogate" branch when
any unit is unpaired, then escapes every surrogate unit and always chooses
single quotes. A key containing both a lone surrogate and a valid pair, for
example `"\ud800\ud83d\ude00"` (U+1F600 after U+D800), is therefore rendered
with the pair as `\\ud83d\\ude00` instead of retaining the printable U+1F600 in
Python's repr. A key such as `"\ud800'"` also uses the wrong
quote choice: CPython selects double quotes when the string contains a single
quote but no double quote, while this branch always selects single quotes.

The JSON encoder still preserves the UTF-16 units, but `JsonValue::source_repr`
is observable through `SourceMap` debug/repr and is explicitly part of the
author contract's key-repr claim. Render code units incrementally: preserve a
valid high/low pair as one Unicode scalar, apply the shared Python printable
and quote-selection rules, and escape only unpaired surrogates. Add mixed-pair,
quote-selection, and nested-object regressions.

### P2 - the public object snapshot still erases UTF-16 key identity

Location: `src/_src/sourcemap.rs:130-136`.

The internal object representation now compares `JsonString` UTF-16 units
correctly, but public `JsonObject::snapshot()` immediately maps every key
through `to_string_lossy()`. A dynamic object containing `"\ud800"` and
`"\ufffd"` therefore returns two indistinguishable Rust `String` keys, so a
caller using the public snapshot cannot observe the distinction that duplicate
replacement, lookup, repr, and encoding otherwise preserve. This is not a
parser duplicate-order defect, but it contradicts the public method's
the current object-entries wording and the implementation's UTF-16 retention
claim.

Return UTF-16-bearing keys from the exact snapshot API (or make the lossy
conversion explicitly private/compatibility-only and expose a UTF-16 snapshot)
and add a direct snapshot regression. If the public dynamic JSON inspection
surface is intentionally out of scope, narrow/document the method instead of
claiming complete key retention.

## Re-verified fixes

- Object storage and duplicate replacement compare UTF-16 units, preserve the
  first key position, and JSON-encode lone surrogates without lossy conversion.
- The arbitrary-precision integer/binary64 comparator avoids integer-to-float
  narrowing and is routed through every numeric `SourceMapValue`/`JsonValue`
  arm, including bool/int/float combinations, signed zero, and non-finite
  values. The existing NaN equality adaptation is retained consistently.
- Non-string `mappings` values now use the source `bytes(..., encoding="ascii")`
  TypeError class/message and remain after the ordered five-field lookup phase.
- Valid numeric prefixes now leave malformed suffixes for the enclosing
  delimiter/extra-data phase, and syntax positions count Unicode code points
  rather than UTF-8 bytes. The sign-only edge above remains.

## Checks and evidence

- `cargo test --test sourcemap_json_test --test sourcemap_test -- --nocapture`:
  12 + 18 passed.
- `cargo clippy --test sourcemap_json_test --test sourcemap_test -- -D warnings`:
  passed.
- `cargo fmt --all -- --check` and `git diff --check`: passed.
- The project-local `.gitnexus/query-mcp.mjs` confirmed separate `jax` and
  `rust-jax` repositories; the upstream `jax` index is full-retention at the
  pinned commit. The candidate Rust index is stale for this SHA. No graph,
  index, Cargo, source, or native files were changed by this review.

The broader source-mapper/provider/native frontiers and exact CPython float
shortest-repr parity remain outside this bounded review.
