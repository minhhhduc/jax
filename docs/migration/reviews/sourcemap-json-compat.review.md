# Review: SourceMap JSON compatibility

Candidate reviewed: `96ecfad2a231e53a0327b24d313c3385f8becdba`
(`work/sourcemap-json-compat`), based on the SourceMap mapping-stop fix.

Scope compared with JAX 0.12.1 at
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`, especially
`jax/jax/_src/sourcemap.py:36-67, 150-164`, CPython 3.12's `json.decoder`
and `json.scanner`, and the SourceMap JSON/field contracts. No Python runtime
or oracle was used.

## Findings

### P1 — UTF-16 object keys are lossy and duplicate incorrectly

Locations: `src/_src/sourcemap.rs:1089-1099`, `src/_src/sourcemap.rs:181-195`,
and `src/_src/sourcemap.rs:120-132`.

Trigger with a dynamic nested object such as a `version` value containing both
keys `"\\ud800"` and `"�"`. The parser decodes the keys as `JsonString`, then
immediately calls `to_string_lossy()`. Both keys can therefore become the same
replacement-character `String`; duplicate replacement removes one key and
changes insertion order/cardinality. Serialization and source repr also
reconstruct keys from that lossy `String`, so a lone-surrogate key cannot
round-trip and `get_value()` cannot address it faithfully.

The source decoder retains a Python `str` containing the lone UTF-16 surrogate
and treats it as distinct from U+FFFD. The candidate already has the correct
UTF-16 carrier for values; the object-key carrier must use the same one.

Suggested minimum fix: make ordered object keys `JsonString` (or an equivalent
UTF-16 identity value), compare keys by code units, and use the original key
when looking up, repr-formatting, and JSON-encoding. Add duplicate-key tests
with lone-surrogate and replacement-character keys.

### P1 — integer/float equality rounds arbitrary integers through `f64`

Locations: `src/_src/sourcemap.rs:220-224` and
`src/_src/sourcemap.rs:284-288`.

Trigger with JSON values `9007199254740993` and `9007199254740992.0` in
corresponding fields. The candidate converts the `BigInt` to `f64`, rounds it
to `9007199254740992.0`, and reports equality. Python's `int == float`
comparison is exact at this boundary and reports inequality. The same issue
affects any large integer whose conversion rounds to an equal binary64 value;
it is observable through `JsonValue` equality and `SourceMap` equality.

The implementation also omits some cross-view numeric arms, for example
`SourceMapValue::Bool(true)` versus `SourceMapValue::Json(JsonValue::Integer(1))`,
and direct typed `Integer` versus typed `Float`. These should follow Python's
`True == 1 == 1.0` rule where the corresponding views are compared.

Suggested minimum fix: implement an exact BigInt/binary64 comparator (compare
sign, finiteness, integral range, and exact mantissa/exponent without narrowing
the integer), then route every numeric `JsonValue`/`SourceMapValue` cross-kind
pair through it. Preserve the parser's cached non-finite constant behavior;
do not replace it with a blanket NaN assertion.

### P1 — wrong-type `mappings` uses the wrong source error

Locations: `src/_src/sourcemap.rs:841-848`; source operation is
`jax/jax/_src/sourcemap.py:55` followed by
`deserialize_mappings` at `:150-155`.

Trigger with a valid object whose `mappings` value is `null`, `true`, a number,
an array, or another non-string JSON value. The pinned source passes the value
to `bytes(mappings_str, encoding="ascii")`, which raises the Python
`TypeError`-family error for a non-string encoding argument. The candidate
returns `SourceErrorClass::AttributeError` with
`"object has no attribute 'split'"`, a message from a different implementation
shape. Required-field lookup order is otherwise preserved before this phase.

Suggested minimum fix: retain the parse-all and five-key access order, but map
non-string mappings values to the source TypeError class/message for the
`bytes(..., encoding=...)` operation. Add null/bool/int/list cases, not only a
wrong string-content case.

### P1 — malformed-number diagnostics do not match CPython's scanner phase

Locations: `src/_src/sourcemap.rs:1187-1216`; comparison source is CPython
3.12 `Lib/json/scanner.py:10-12, 43-50` and `Lib/json/decoder.py:309-317`.

The CPython scanner's number regex stops before the malformed suffix, then the
top-level decoder reports `Extra data` at the first unconsumed character for
`01`, `1.`, and `1e` (and their signed/exponent variants). The Rust parser
consumes the zero/dot/exponent marker and instead reports `Expecting ','
delimiter` or `Expecting value` at a later position. The error class remains a
ValueError adaptation, but source message and position are observably wrong.
Additionally, `JsonParser::syntax` computes `line`, `column`, and `char`
directly from the UTF-8 byte offset. CPython reports offsets in Unicode
codepoints, so a malformed token after a non-ASCII character (for example,
`["é",1.]`) receives a different position even when the malformed-number
phase is corrected.

Suggested minimum fix: make number scanning stop at the same valid numeric
prefix as CPython, then let the enclosing array/object or top-level trailing
data phase produce the corresponding delimiter/`Extra data` diagnostic. Add
exact message and character-position tests for `01`, `1.`, `1e`, `1e+`, and
`1e-`, including nested values and non-ASCII prefixes; compute positions in
Unicode codepoints rather than UTF-8 bytes.

## Re-verified behavior

The parser does parse the complete document before ordered field access,
preserves duplicate-key first position for ordinary Unicode keys, retains
JSON list/object dynamic values through both getters, releases object/array
locks before cloning or formatting, preserves signed zero/non-finite values,
enforces the 4300-digit integer limit, and emits declaration-order keys with
Python separators and ASCII string escaping. The CPython 3.12 cached NaN
constant condition was checked: parsed NaNs are not rejected merely because
they are NaN, while the pinned SourceMap helper's actual `assert x > 0` is
unrelated to this JSON parser.

The existing VLQ decoder, optional-field EOF behavior, mapping-line EOF fix,
live sequence aliases, generator state, and dataclass-style typed getters were
not changed by this JSON slice and remain green under the focused regression
suite. Float formatting vectors outside the existing verified set (notably
`1e15`, `1e16`, and adversarial `1.000...` shortest forms) remain unproven;
no additional formatter mismatch was asserted without an independent source
derivation.

## Checks

- `cargo test --test sourcemap_json_test --test sourcemap_test -- --nocapture`:
  8 + 18 passed.
- `cargo clippy --test sourcemap_json_test --test sourcemap_test -- -D warnings`:
  passed.
- `cargo fmt --all -- --check`: passed.
- `git diff --check`: passed.

No full workspace rerun, experimental source-mapper integration, arbitrary
provider protocol, or fresh Rust GitNexus index was performed. The candidate
Rust index is stale for this SHA; no graph/index/Cargo/source mutation,
commit, or push was made. Those broader frontiers remain separate from the
four JSON-scope findings above.
