# SourceMap JSON compatibility implementation

This implementation is bounded to the pinned SourceMap.from_json and
SourceMap.to_json entry points. It keeps the existing typed constructor and
live SourceSequence handles, while the JSON path uses the same SourceMap type
with a public SourceMapValue field view.

JsonValue is private to the source-map boundary in spirit (its module exports
are public only so the field-view enum can be inspected by Rust callers). It
retains JSON booleans, arbitrary integers, binary64 floats, non-finite Python
constants, UTF-16 strings including lone surrogates, list-kind arrays, and
insertion-ordered objects. Object keys retain UTF-16 identity, so lone
surrogates remain distinct from replacement characters through duplicate-key
replacement, lookup, repr, and JSON encoding. Duplicate object keys replace
the existing value without moving its first position. Guards around dynamic
objects and arrays are short; values are cloned or formatted after unlocking.
The public `JsonObject::snapshot` also returns the exact `JsonString` keys;
lossy conversion is limited to the explicitly named display helper.

The parser intentionally does not use a schema pass. It parses the complete
document before the ordered version, sources, sourcesContent, names, and
mappings accesses. Only the mapping operation requires an ASCII string;
non-string mappings use the source `bytes(..., encoding="ascii")` TypeError
boundary, while the other annotation-shaped fields retain their actual JSON
values. Top-level and missing-key failures use the existing SourceError
class/message boundary. Malformed numbers stop at the same valid prefix as
CPython's scanner, and syntax positions count Unicode code points rather than
UTF-8 bytes. Unicode escapes, trailing input, and recursion overflow are
reported as source ValueError/RuntimeError adaptations with source positions.
The Python 3.12 default integer-string limit of 4300 digits is explicitly
enforced; ordinary integers remain arbitrary precision rather than being
narrowed to a machine integer.

Numeric equality uses exact binary64 decomposition for arbitrary integers (no
integer-to-float narrowing), including all bool/int/float field-view arms.
Python repr decodes valid surrogate pairs while retaining lone surrogates and
selects its quote style from the complete decoded string.
The formatter emits the source's five keys in declaration order with default
Python separators and ASCII escaping. It emits NaN, Infinity, and -Infinity,
preserves signed zero, and pads scientific exponents to Python's two-digit
form. Rust DefaultHasher remains only the existing bounded numeric hash
adaptation; this change does not claim CPython numeric hash parity.

Focused coverage is in tests/sourcemap_json_test.rs, alongside the existing
SourceMap/generator suite. The experimental source-mapper callers, arbitrary
provider protocols, exact CPython float shortest-repr parity outside the
verified binary64 formatter cases, and broader JSON runtime behavior remain
active frontiers.
