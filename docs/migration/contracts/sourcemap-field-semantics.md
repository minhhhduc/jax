# SourceMap field semantics and frozen-sequence contract

Status: research-only dependency contract. This document does not implement
`SourceMap`, change its exports, or close the `sourcemap` or experimental
source-mapper subtrees.

The source authority is JAX 0.12.1 at
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`, primarily
`jax/jax/_src/sourcemap.py:36-65, 168-235`. The Python dataclass behavior is
the Python 3.12 `dataclasses` contract:
<https://docs.python.org/3.12/library/dataclasses.html>. The mapping format is
the TC39 source-map specification:
<https://tc39.es/source-map/>.

## Source class and field contract

The source class is:

```python
@dataclass(frozen=True, slots=True)
class SourceMap:
  version: int
  sources: Sequence[str]
  sources_content: Sequence[str]
  names: Sequence[str]
  mappings: Mappings
```

All five fields are required and remain in declaration order. `frozen=True`
forbids rebinding a field after construction; it does not recursively freeze a
list supplied as a field. Consequently these are distinct source behaviors:

```text
SourceMap(..., sources=["a"], ...).sources.append("b")  # allowed
SourceMap(..., sources=("a",), ...).sources += ("b",) # frozen assignment error
```

The constructor retains the supplied sequence object. A list passed to two
objects remains a shared mutable alias, while a tuple remains immutable. A
Rust adaptation must preserve that observable list/tuple distinction rather
than converting every `Sequence` to a `Vec`.

`Mappings` is `Sequence[Sequence[Segment]]`, and `Segment` is the union of a
one-, four-, or five-element tuple. The sequence kind exists at every nested
mapping level; segment arity is also data. An outer list containing inner
tuple lines is not interchangeable with an outer tuple containing inner list
lines for equality, representation, or mutation.

`sources_content` is annotated as `Sequence[str]`, but the pinned JSON fixture
and `from_json` implementation accept `None` entries (`sourcesContent` is
`[None, ...]`). The Rust `Option<String>` element is therefore a useful JSON
adaptation, but it must be carried by the sequence-kind adapter and must not be
treated as evidence that all source constructor inputs are lists of options.

## Equality, hash, and representation

Dataclass-generated equality compares the fields in order after the static
same-class check. Python sequence equality distinguishes list from tuple, so
equal element values with different sequence kinds compare unequal. Mutable
list contents are read at comparison time; aliases observe later mutations.
Nested mappings and segment tuple arity participate in the same rule.

With `frozen=True` and the default `eq=True`, Python supplies a dataclass hash
that attempts to hash the field tuple. A list at any hashed sequence position
raises Python's unhashable-list `TypeError`; an all-tuple value can hash when
every nested value is hashable. The Rust port must not derive `Hash` merely
because `Vec<T>` implements Rust hashing. A source-specific fallible hash
operation may return the project's typed `TypeError` for list-bearing values
and compute tuple hashing for an entirely hashable tuple representation. A
blanket Rust `Hash` implementation would make unhashable Python values
hashable and is not source-faithful.

The generated dataclass repr is Python-shaped and uses declaration order:

```text
SourceMap(version=3, sources=['foo.js'], sources_content=[None], names=[], mappings=[[(0,)]])
```

It uses Python string quoting, `None`, list brackets, tuple parentheses (with
the one-element trailing comma), and the nested segment arity. Current Rust
`Debug` output (`SourceMap { ... }`) and `Vec<BigInt>` segments cannot claim
this repr. Reuse the existing `deprecations::python_repr` string escaping
helper where its documented behavior covers a field; add a small typed
sequence/segment formatter rather than a universal reflection framework.

## JSON and mapping behavior

`from_json` calls `json.loads`, reads the five keys, and decodes the mapping
string. JSON arrays are Python lists, so a JSON-created `SourceMap` starts with
list-kind fields. `to_json` emits arrays for either a list or tuple field;
JSON round-tripping therefore preserves values but intentionally cannot
preserve the original list/tuple kind. `None` in `sourcesContent` is emitted
as JSON `null`. Arbitrary-precision integer versions must remain exact.

The current Rust implementation preserves the important structural JSON and
VLQ behavior, but there are two concrete source-fidelity gaps to keep visible:

1. Python's `json.dumps(data)` emits its insertion-ordered keys (`version`,
   `sources`, `sourcesContent`, `names`, `mappings`) and default spaces. The
   current `serde_json::Map`/`to_string` path is compact and, without the
   `preserve_order` feature, orders map keys by the map implementation. The
   existing test parses both strings with `json.loads`, so it does not detect
   this observable string difference. Whether exact textual JSON is required
   or structural JSON equivalence is the accepted Rust boundary must be
   decided before closing this class.
2. `MappingsGenerator::mappings()` returns the live `_mappings` list in the
   source (`sourcemap.py:233-235`). Rust returns `self.mappings.clone()` at
   `src/_src/sourcemap.rs:384-386`; mutations made by a later
   `new_group`/`new_segment` are therefore invisible through an earlier Rust
   result. This is an actual aliasing translation gap, not an annotation
   assumption.

The existing explicit Rust error adaptation is retained as a boundary: Rust
returns `SourceMapError` for truncated/invalid VLQ, invalid JSON shape,
non-ASCII mappings, missing builder groups, and invalid segment lengths. It
must not alter valid bytes, relative-index arithmetic, arbitrary-precision
values, or operation order. One current order difference is source-visible:
`MappingsGenerator.new_segment` checks the source `len(seg) >= 1`, then the
current group, before its final invalid-length assertion; Rust checks segment
length before `current_group`. The focused contract tests should either retain
the accepted Rust error policy with its documented order or fix it explicitly.

The pinned source also performs little runtime validation in `from_json`:
`json.loads` values are passed into the dataclass without enforcing the type
annotations. The current Rust parser deliberately requires an integer JSON
version and string arrays (with nullable `sourcesContent`). This typed boundary
is reasonable for the first Rust API, but it is a source compatibility choice,
not a fact supplied by the annotations. If permissive inputs such as a JSON
boolean version, float version, or non-string array element must be retained,
the adapter needs an explicit dynamic-value contract; it must not silently
claim exact Python acceptance.

## Current Rust mapping and readiness

The Rust source is `src/_src/sourcemap.rs`, exported by
`src/_src/mod.rs:20`. It currently has:

| Source field/operation | Current Rust representation | Readiness gap |
| --- | --- | --- |
| `version: int` | `BigInt` | Exact numeric width is ready; frozen field/private constructor is not. |
| `sources`, `names` | `Vec<String>` | List/tuple kind, aliasing, frozen field assignment, and source repr are lost. |
| `sources_content` | `Vec<Option<String>>` | JSON null is retained, but sequence kind/aliasing and constructor typing are lost. |
| `mappings` | `Vec<Vec<Vec<BigInt>>>` through aliases | Nested sequence kinds, live aliases, tuple segment arity, source equality/hash, and repr are lost. |
| `SourceMap` traits | `Clone`, Rust `Debug`, derived `PartialEq`/`Eq` | Debug is not Python repr; equality conflates list/tuple and uses copied Vec storage; no source hash boundary exists. |
| fields | All `pub` | Direct Rust assignment violates frozen dataclass semantics. |
| `from_json`/`to_json` | `serde_json` arbitrary precision | Structural round trip is covered; exact string formatting/order and dynamic source permissiveness remain active. |

The direct Rust literal in `tests/sourcemap_test.rs:67-82` must migrate with
the field representation. No implementation should make fields private while
dropping the ability to mutate a legitimately list-backed sequence through a
shared handle. Existing JSON/VLQ methods and their error types remain the
behavioral base; this contract does not authorize rewriting them or adding a
Python/runtime object layer.

## Minimal typed representation proposal

Reuse the project's established identity-bearing storage patterns (`Arc`,
`RwLock`, `Arc<[T]>`, `SharedList<T>`, and the aliased `PyArgs` handles) before
adding any container engine. A narrow source-map-specific adapter is enough:

```text
SourceSequence<T> =
    List(Arc<RwLock<Vec<T>>>)
  | Tuple(Arc<[T]>)

SourceSegment =
    One(BigInt)
  | Four([BigInt; 4])
  | Five([BigInt; 5])
```

The nested mapping field is then a `SourceSequence<SourceSequence<SourceSegment>>`.
`sources` and `names` use `SourceSequence<String>`;
`sources_content` uses `SourceSequence<Option<String>>`. `version` remains a
`BigInt`. This preserves list/tuple kind, shared list content mutation, tuple
immutability, nested aliases, and segment arity without a global registry,
Python object, callback erasure, or forced `Send + Sync` bound.

The exact synchronization carrier remains a design choice: the existing
`Arc<RwLock<Vec<T>>>` pattern is already used for shared Jaxpr/PyArgs lists,
but a future single-threaded source-value adapter could use an equivalent
`Rc<RefCell<Vec<T>>>`. No choice may change alias identity, expose a field
rebinding setter, or hold a lock across user/provider callbacks. The adapter
must provide short-guard list access/mutation and cloned handles, not snapshots
that silently break source aliasing.

`SourceMap` should make its five fields private, provide a typed constructor
that retains the supplied handles, and expose read-only field getters returning
the sequence handles. `from_json` should construct list-kind sequences;
`to_json` should serialize either kind as arrays. A future constructor may
accept narrow list/tuple providers, but arbitrary `Sequence` implementations
remain active until a typed Rust provider/error protocol is defined.

Equality must compare sequence kind and current contents, not `Arc` pointer
identity. A list mutation through one alias must affect later equality and
repr. Hashing should be an explicit fallible source operation, not a derived
Rust trait. The source repr should format nested sequences and `One`/`Four`/
`Five` segments exactly, including string quote selection and singleton tuple
commas. The existing manual JSON/VLQ APIs can consume the adapter through
short read views; no traced array or native backend is implicated.

## Callers, exports, and active dependency frontier

The pinned source exports `SourceMap` and `MappingsGenerator` through
`jax.experimental.source_mapper`. Construction callers include:

- `jax/experimental/source_mapper/mlir.py:44-80`;
- `jax/experimental/source_mapper/hlo.py:40-147`; and
- `jax/experimental/source_mapper/jaxpr.py:40-70`.

The Rust tree currently exports only `src::_src::sourcemap`; the experimental
source-mapper modules and their `SourceMapDump`/pass-registration consumers
are not present. They remain active and must consume the typed representation
later rather than forcing `SourceMap` to be a plain JSON-only value now.
Current Rust coverage is `tests/sourcemap_test.rs` (7 tests): VLQ and segment
round trips, one JSON round trip with null contents and a huge version,
builder output/errors, and function-like macro parity. Those tests do not yet
exercise field reassignment, list/tuple distinctions, nested aliasing, exact
repr/hash, or live `MappingsGenerator.mappings()` behavior.

## Verification plan before implementation

Add Rust-only focused tests and compile fixtures for:

1. private/frozen fields: direct assignment must fail to compile while a
   list-backed getter still permits explicit interior mutation;
2. list and tuple constructors, same-content inequality across kinds, shared
   list aliases, tuple immutability, nested mapping aliases, and exact segment
   arity;
3. source repr for strings containing both quote kinds, `None`, empty and
   singleton tuples, lists, nested mappings, and all five field labels;
4. fallible source hashing: list-bearing values report the source unhashable
   error, while all-tuple values hash only when every nested value is hashable;
5. `from_json` list-kind construction, null contents, arbitrary-precision
   versions, and `to_json` structural round trips plus the selected textual
   ordering/spacing policy;
6. `MappingsGenerator.mappings()` live alias behavior and the source order of
   invalid-length versus missing-group errors; and
7. the existing VLQ bytes, relative state, JSON error classes, and macro
   forwards unchanged.

No test should execute Python or use a Python oracle. Experimental source-map
callers, dynamic `Sequence` providers, exact Python `json.dumps` formatting,
runtime descriptor behavior, and native pretty-printer integration remain
separate active tests/frontiers.

## Coordinator decisions from the existing requirements

1. Typed list/tuple constructors and narrow fallible sequence providers are
   required where the source accepts them. Preserve provider errors and order;
   a typed first batch does not establish complete class coverage.
2. Preserve the default `to_json()` output spelling, insertion key order,
   spacing and escaping. Parsed equivalence alone is insufficient evidence
   for a source API that returns a string. Preserve source numeric formatting
   and supported non-finite/Unicode edge cases, rather than silently adopting
   a stricter JSON subset.
3. Reuse the existing `Arc<RwLock<_>>` identity-bearing metadata pattern,
   releasing short guards before callbacks, cloning arbitrary payloads,
   hashing or formatting. Do not add unnecessary Send/Sync requirements.
4. Preserve the permissive values accepted by source `json.loads` and the
   dataclass constructor. Annotations do not authorize new schema validation;
   boolean/float/null/non-string fields fail only at the actual source codec
   or access boundary when the baseline fails there. Investigate the minimal
   faithful JSON-value adapter using installed dependencies before proposing
   additional machinery. This does not authorize a general Python VM.

These decisions follow the confirmed behavior-preservation goal; no new user
approval is inferred. SourceMap remains active until implementation and
verification establish the full field/JSON contract. A private `Vec` plus
read-only getters, an unconditional `Hash` derive, or a marker-only dataclass
attribute would close the class falsely by losing source sequence kind,
aliasing, mutation, hash, or repr behavior.
