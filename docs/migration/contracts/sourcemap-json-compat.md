# SourceMap JSON compatibility contract

Status: research and planning only. This document does not change the Rust
implementation, tests, dependencies, or graph state. It is the JSON-specific
follow-up to sourcemap-field-semantics.md and sourcemap-next-batch.md; it does
not claim that SourceMap, the source-mapper package, or JSON support is
complete.

## Authority and current boundary

The source is JAX 0.12.1 at commit
f89b64d60e936e8612f15d8d5dd0c0003d5007fb, specifically
jax/jax/_src/sourcemap.py:36-67. The relevant source is deliberately small:

    @classmethod
    def from_json(cls, json_data: str) -> SourceMap:
      data = json.loads(json_data)
      return cls(
          version=data["version"],
          sources=data["sources"],
          sources_content=data["sourcesContent"],
          names=data["names"],
          mappings=deserialize_mappings(data["mappings"]),
      )

    def to_json(self) -> str:
      data = {
          "version": self.version,
          "sources": self.sources,
          "sourcesContent": self.sources_content,
          "names": self.names,
          "mappings": serialize_mappings(self.mappings),
      }
      return json.dumps(data)

The field-read order is therefore version, sources, sourcesContent, names,
then mappings; mapping decoding is last. An annotation such as Sequence[str]
is not runtime validation. json.loads first produces ordinary Python values,
and each value is accepted by the dataclass constructor until a later
operation actually uses it. JSON arrays are Python lists and sourcesContent
may contain None. to_json always emits arrays for either a list or tuple field,
so JSON round-tripping intentionally loses sequence kind.

The current typed baseline is primary source revision
eb13c6efc52861e00460042cda87959568dbfd1f,
src/_src/sourcemap.rs:174-223,458-513. Its constructor and getters retain
the established live SourceSequence handles. Its JSON adapter currently
requires an object, parses version as BigInt, requires string arrays, and uses
compact serde_json output. That is a useful typed Rust boundary, but it is not
equivalent to the source JSON boundary and must not be described as such.

## Installed capability audit

The checked dependency versions are:

| dependency | installed version | current feature evidence | consequence |
| --- | --- | --- | --- |
| serde_json | 1.0.157 (Cargo.lock) | default, std, arbitrary_precision (cargo tree -e features -i serde_json@1.0.157) | arbitrary-precision parsed number text is available through Number::as_str(); Value::Object is not insertion ordered in this build |
| indexmap | 2.14.2 (Cargo.lock) | direct default/std dependency; not enabled as serde_json's map backend | can back a private ordered source-map object without a new crate |
| serde_json raw_value | available in the installed crate, not enabled | serde_json-1.0.157/Cargo.toml defines raw_value = []; value::RawValue is gated by that feature | a future Cargo feature-only change can borrow/store a validated raw JSON value, but it does not by itself supply Python number/string semantics |
| serde_json preserve_order | available in the installed crate, not enabled | map.rs aliases MapImpl to BTreeMap unless this feature is enabled, and to IndexMap when enabled | enabling it would preserve object insertion order for Value, but a private ordered field object remains narrower and avoids changing every JSON map in the crate |

arbitrary_precision is useful but not sufficient. The installed source
documents that parsed positive exponents are normalized to include + in
Number::as_str() (for example 1e140 becomes 1e+140), so it cannot be treated
as an exact Python float spelling store. serde_json also represents finite JSON
numbers only: Number::from_f64 rejects non-finite values, and the
deserializer's number grammar has no NaN/Infinity tokens. Python 3.12's
default decoder accepts those constants, and its default encoder emits them.
The serde error source explicitly rejects a lone leading surrogate in a
\uXXXX escape (read.rs:994,1040); Python's decoder retains a lone surrogate
as a Python string character and its default ASCII encoder emits it as an
escape. These are verified source limitations, not assumptions.

RawValue retains the original bytes of one valid JSON value and can be
serialized without minifying that value. It cannot make invalid-JSON Python
extensions (NaN, Infinity) valid, cannot represent a decoded Python lone
surrogate as a Rust String, and cannot preserve a json.loads object after
duplicate-key replacement by itself. It is useful for a narrow token-preserving
adapter only after the source-map field boundary has decided which values are
needed.

## Source-defined JSON behavior to preserve

The following are source facts, not product choices:

* json.loads accepts a top-level JSON value first; from_json then indexes it
  with the five string keys in the order shown above. A missing key is a
  KeyError at that position. A scalar or array top-level value fails at the
  first string-key operation. No required key may be probed out of order.
* JSON object duplicate keys are accepted by the standard decoder and the last
  pair supplies the value. Python dict replacement retains the key's original
  insertion position. A source adapter must therefore use ordered pairs plus
  last-value replacement, not sorting or an unordered map.
* version may be true, false, null, a float, a string, an array, or an object
  at construction time because the annotation is not checked. The same is
  true of sources, sourcesContent, and names until a later operation needs
  their sequence behavior. mappings reaches deserialize_mappings last and is
  required to be string-like by that operation. The adapter must preserve this
  phase distinction rather than rejecting values during a schema pass.
* json.dumps defaults are ensure_ascii=True, allow_nan=True, sort_keys=False,
  indent=None, and separators (', ', ': '). The five source keys are inserted
  in declaration order. Output must retain those spaces, key order, ASCII
  escaping (including lone-surrogate escapes), non-finite spellings, signed
  zero, and Python float/exponent formatting.
* JSON arrays created by from_json are mutable list-kind fields. The existing
  Rust typed constructor must continue retaining live list aliases and tuple
  kind; JSON construction may use a separate list-backed dynamic field view,
  but must not snapshot or silently convert typed constructor handles.

The Python 3.12 standard-library source supporting encoder defaults and
escaping is Lib/json/encoder.py, notably JSONEncoder.__init__ and
py_encode_basestring_ascii. Decoder constants, surrogate handling, and
duplicate-pair replacement are in Lib/json/decoder.py. Tagged source URLs:

* https://github.com/python/cpython/blob/v3.12.0/Lib/json/encoder.py
* https://github.com/python/cpython/blob/v3.12.0/Lib/json/decoder.py
* https://github.com/python/cpython/blob/v3.12.0/Lib/json/__init__.py

No Python process or runtime oracle is part of this contract.

## Smallest complete design

The implementation should be one SourceMap-specific adapter, not a general
Python value runtime. Keep SourceMap::new, its typed SourceSequence list and
tuple constructors, live handle getters, nested mapping aliases, and the
existing VLQ/mapping error boundary unchanged for typed Rust callers.

Introduce one private, source-map-owned dynamic value representation for JSON
fields:

    JsonFieldValue =
        Null | Bool(bool) | Integer(BigInt) | Float(f64) | String(JsonStringText)
      | Array(Arc<RwLock<Vec<JsonFieldValue>>>)
      | Object(Arc<RwLock<IndexMap<String, JsonFieldValue>>>)

Integer tokens are decoded to arbitrary-precision integers. Tokens with a
fraction/exponent are decoded to binary64, matching Python's default
`parse_float=float`, including overflow to infinity, underflow and signed zero.
The encoder formats that value; it must not preserve the original float token
as output. For example, `1.00000000000000000001` re-encodes as `1.0`, and
`1e400` as `Infinity`. JsonStringText must be able to retain
a decoded scalar string plus an escaped lone-surrogate token; it must not
force an invalid UTF-16 surrogate into Rust String. The adapter owns only JSON
values created by from_json; it is not a public replacement for
SourceSequence<T>, and it must use short lock guards before cloning, formatting,
comparison, or encoding. IndexMap gives the required ordered object and
last-value replacement semantics. No generic Clone, callback, or provider runs
while a guard is held.

Parsing should first be a bounded feasibility spike:

1. Use serde_json::Deserializer/visitor and RawValue with the existing
   arbitrary_precision feature to confirm the structural path and ordered-pair
   capture. If the implementation enables raw_value and preserve_order, those
   are existing serde_json features, not new dependencies; the feature change
   must be isolated to this batch.
2. Keep the visitor for ordinary strict JSON structure, but route the three
   source extensions that serde_json cannot represent—NaN/Infinity and lone
   UTF-16 surrogates—through a small source-map lexical token reader. It may
   use only std, serde_json validation primitives, and IndexMap. It must not
   become a generic permissive JSON VM. If the feasibility spike cannot safely
   compose the visitor with those tokens, the reader owns the entire narrow
   document and delegates only scalar validation; this is an implementation
   seam, not permission to narrow source acceptance.
3. Build the five fields by performing the exact ordered key accesses. Store
   dynamic values in the private representation until the actual source
   operation: mappings decodes only after the first four accesses; arrays
   become JSON list-kind views; a typed-compatible value may additionally
   expose a typed SourceSequence view without copying its live handle.
4. Preserve the existing typed API by making field getters return a
   source-shaped adapter with two cases: a live typed SourceSequence for values
   constructed through SourceMap::new, and a JSON list/value view for from_json.
   The adapter exposes snapshots only as an explicit operation; it never
   replaces the live typed getter with a copied Vec. Invalid annotation values
   remain observable through the dynamic view and fail when the requested
   source operation is attempted, with the shared SourceMapError/SourceError
   boundary documenting Rust error-class adaptation.
5. Implement to_json with a private Python-default formatter rather than
   serde_json::to_string(Value): fixed five-key insertion order, ', ' and ': ',
   ASCII string escaping, Python non-finite tokens, signed-zero and shortest
   binary64 spelling with Python exponent/decimal formatting. Typed sequences are read through released snapshots;
   list aliases remain live until this read. serde_json remains useful for
   validating ordinary values and arbitrary-precision structural subtrees, but
   must not silently select compact output or Rust float formatting.

This is the smallest route that can be complete for the source boundary while
retaining typed Rust ergonomics. A serde_json::Value-only change is not
complete: the current map is a BTreeMap, finite-only number handling loses
source spellings/extensions, strings cannot carry lone surrogates, and typed
SourceMap fields cannot retain arbitrary annotation values. A second general
dynamic framework is also prohibited.

## Staged implementation and verification

1. Add the private JSON value/token adapter and ordered duplicate-key parser;
   add source-error variants only through the existing wrapper. Verify valid
   JSON structure, duplicate replacement, arbitrary integer text, Python
   constants, escaped Unicode, lone surrogates, and malformed JSON positions.
2. Add dynamic field storage/views while retaining the typed constructor,
   live list/tuple handles, nested mapping aliases, and source-shaped getters.
   Verify every field's permissive annotation boundary and exact
   version -> sources -> sourcesContent -> names -> mappings failure order. Do
   not add a schema validator.
3. Replace to_json formatting with the five-key Python-default formatter.
   Verify insertion order, spaces, ensure_ascii, duplicate-free output,
   NaN/Infinity/-Infinity, -0.0, exponent cases, huge integers, non-ASCII text,
   and a lone surrogate. Verify typed list and tuple inputs serialize as arrays
   and live aliases are read at call time.
4. Re-run the existing SourceMap VLQ/alias/generator suites, then add the
   exact vectors below. Run focused tests, strict clippy, fmt, and diff checks;
   no Python runtime, native code, graph/index refresh, or dependency addition.

The numeric source_hash contract remains the existing bounded Rust
DefaultHasher adaptation; this document does not promise CPython numeric hash
parity. Provider protocols and source-mapper/native frontiers remain active
separately.

## Exact source-derived vectors

These are fixtures for a Rust-only test suite. Expected results are derived
from the cited CPython 3.12 source and the pinned SourceMap operation order;
they are not runtime-oracle output.

### Successful construction or deferred operation

    {"version": true, "sources": [], "sourcesContent": [], "names": [], "mappings": ""}
    {"version": 1.0, "sources": [1, null, {}, false], "sourcesContent": [null, "x"], "names": [2], "mappings": ""}
    {"version": null, "sources": [], "sourcesContent": [], "names": [], "mappings": ""}
    {"version": 123456789012345678901234567890, "sources": [], "sourcesContent": [], "names": [], "mappings": ""}
    {"version": NaN, "sources": [], "sourcesContent": [], "names": [], "mappings": ""}
    {"version": Infinity, "sources": [], "sourcesContent": [], "names": [], "mappings": ""}
    {"version": -Infinity, "sources": [], "sourcesContent": [], "names": [], "mappings": ""}

The first four fields are accepted into the dataclass representation; only an
operation that needs an integer/sequence/mapping value may fail. The final
three are Python's default json.loads constants and must not be rejected as
strict JSON if source compatibility is claimed.

Duplicate-key and ordering fixture:

    {"version": 1, "version": 2, "sources": [], "sourcesContent": [], "names": [], "mappings": ""}

The effective version is 2; replacement does not move the version key in the
ordered object model. Canonical to_json output for an ordinary typed map is:

    {"version": 3, "sources": [], "sourcesContent": [], "names": [], "mappings": ""}

### Failure phase and key order

    {}
    {"version": 3}
    {"version": 3, "sources": []}
    {"version": 3, "sources": [], "sourcesContent": [], "names": []}
    []
    null
    {"version": 3, "sources": [], "sourcesContent": [], "names": [], "mappings": null}

The first four fail at the first missing key in the stated order. The last
three fail at top-level string-key access or the final mapping decode; they
must not be reported as an early typed-array/schema error.

### Text and number spelling

    {"version": -0.0, "sources": ["é", "\\ud800"], "sourcesContent": [null], "names": [], "mappings": ""}
    {"version": 1e140, "sources": [], "sourcesContent": [], "names": [], "mappings": ""}
    {"version": 1e-06, "sources": [], "sourcesContent": [], "names": [], "mappings": ""}

For to_json, ordinary strings use ASCII escapes (é is emitted as a Unicode
escape), the lone surrogate is emitted as \\ud800, non-finite values use NaN,
Infinity, and -Infinity, and the five-key output keeps the exact spaces shown
above. Number formatting must be verified against the Python encoder policy
before implementation declares the token model complete; serde_json's
documented exponent normalization is not silently substituted.

## Explicitly active boundaries

This plan closes neither exact CPython numeric hashing nor arbitrary provider
protocols. It also does not implement the experimental source-mapper callers,
dynamic compiler values, native pretty-printers, JSON schema validation, or a
Python object runtime. The mapping decoder/generator source-order fixes are
separately scoped. A future implementation may report a technical blocker if
the no-new-dependency requirement makes a faithful lone-surrogate/non-finite
adapter impossible, but it must not silently narrow the accepted source inputs
or call that reduced boundary complete.
