# SourceMap next translation batch

Status: planning only. This is the smallest bounded implementation batch after
`sourcemap-field-semantics.md`; it is not a completion claim for SourceMap or
the experimental source-mapper package.

## Authority and scope

The source authority is JAX commit
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`, especially
`jax/jax/_src/sourcemap.py` and its `jax/tests/sourcemap_test.py` fixture. The
Rust baseline is `src/_src/sourcemap.rs` as exported by
`src/_src/mod.rs:20`. The field and coordinator decisions in
`docs/migration/contracts/sourcemap-field-semantics.md` are binding.

This batch addresses only the real frozen-field, list/tuple-kind, nested
alias, and live-generator gaps. It keeps the existing VLQ and JSON entry
points as the behavioral base. It does not implement a Python object runtime,
arbitrary Python `Sequence`, source-mapper compiler passes, native pretty
printers, or new dependencies.

The read-only `jax` dependency graph corroborates `SourceMap`'s five fields,
`SourceMap.from_json`, and the four source-mapper construction paths. Its
`MappingsGenerator.mappings` incoming edges are the three source-mapper
builders and the upstream sourcemap test. Graph output is corroboration only;
the pinned source and this contract win if an integration-time index differs.

## Current impact surface

The current Rust implementation has the following exact seams:

- `src/_src/sourcemap.rs:22-25` defines `Segment` and `Mappings` through
  `Vec`; `SourceMap` at `:29` exposes all five fields publicly and derives
  `Clone`, `Debug`, `PartialEq`, and `Eq`.
- `from_json` at `:110` and `to_json` at `:142` are the existing JSON
  boundary. `decode_segment`/`deserialize_mappings` at `:262`/`:284` and
  `encode_segment`/`serialize_mappings` must continue to accept the existing
  VLQ fixtures and error types.
- `MappingsGenerator::new_group`, `new_segment`, and `mappings` are at
  `:347`, `:354`, and `:385`. `mappings` currently clones its nested `Vec`,
  while pinned Python returns the live `_mappings` list.
- `tests/sourcemap_test.rs` is the only current Rust consumer. Its direct
  `SourceMap` literal at lines 67-82 must move to the typed constructor and
  getters; its seven existing tests remain regression coverage.
- The Rust facade exports `jax::_src::sourcemap`, but has no
  `jax.experimental.source_mapper`/`SourceMapDump` implementation yet. That
  missing package remains an active frontier, not a reason to flatten the
  SourceMap model.

The pinned source callers are `jax/experimental/source_mapper/mlir.py:44-80`,
`hlo.py:40-147`, and `jaxpr.py:40-70`. They construct `SourceMap` from Python
lists and pass `MappingsGenerator.mappings()` directly. The public re-export
is `jax/experimental/source_mapper/__init__.py:15-16`. They must be recorded as
future consumers of the typed handles, but are not Rust implementation work in
this batch.

The pinned Python test fixture also requires the existing VLQ values, segment
bytes `A`, `C`, `AAAA`, `ACDE`, `AACAA`, the JSON data
`{"version": 3, "sources": ["foo.js", "bar.js"],
"sourcesContent": [null, null], "names": ["src", "maps", "are", "fun"],
"mappings": "A,AAAC;;AACDE"}`, and the relative generator output
`A,AAAC;;AACDE`.

## Representation to implement

Use the already established identity-bearing `Arc<RwLock<_>>` pattern. Do not
derive `Send`/`Sync` requirements that the source does not have, and never hold
a sequence guard while calling an arbitrary provider, clone, formatter, hash,
or JSON operation.

Add a narrow source-map-specific sequence adapter:

```text
SourceSequence<T> =
    List(Arc<RwLock<Vec<Arc<T>>>>)
  | Tuple(Arc<[T]>)
```

List construction retains the supplied list handle, so a cloned list handle
observes later pushes/replacements through the same lock. A list read may copy
the per-element identity handles while the guard is held, then clone or format
the pointed-to values after releasing it; it must not call a generic `T: Clone`
operation under the guard. Tuple construction retains immutable built-in
contents. Nested mappings are
`SourceSequence<SourceSequence<Segment>>`; the other fields are
`SourceSequence<String>` or `SourceSequence<Option<String>>`.

Provide typed list and tuple constructors plus narrow fallible provider
adapters wherever the constructor accepts a source sequence. A provider must
be consumed in source field order, return its own typed error unchanged (or
through the existing source-map error adapter), and be called only after any
prior field/provider phase has completed. The adapter must not invoke a
provider while holding a sequence guard. This is a bounded Rust protocol for
owned/list and tuple inputs, not an attempt to support every Python
`collections.abc.Sequence` implementation.

Keep the public raw segment compatibility in this minimum batch. `Segment`
remains a raw `Vec<BigInt>`-compatible value (or an equivalent raw adapter),
because source `encode_segment` accepts an arbitrary-length iterable and the
dataclass annotations do not validate segment arity. `encode_segment` and
`serialize_mappings` must not be narrowed to a `One`/`Four`/`Five` enum. The
decoder may gain a separate valid-arity view later, but it must preserve the
current one/four/five results, arbitrary-precision values, and treatment of a
single optional fifth field including trailing input. Segment tuple arity is a
separate follow-up; the field/list-kind batch must not make currently accepted
raw inputs impossible. The generator may retain its existing borrowed
absolute-input adapter initially, but its emitted storage must use the typed
sequence handles and its `mappings()` must be live.

Make `SourceMap` fields private. Its constructor accepts the typed sequence
handles and retains them; getters return cloned handles, not copied snapshots.
There is no field-rebinding setter. `from_json` constructs list-kind fields,
because JSON arrays are Python lists. `to_json` reads either kind as arrays.
The list mutation API is explicit and short-guarded; tuple handles have no
mutation API.

Implement equality from a released snapshot of each field, comparing sequence
kind and current contents rather than `Arc` identity. This preserves Python's
same-class dataclass comparison, list-versus-tuple inequality, and visibility
of later list mutations. Implement the Python-shaped source representation in
declaration order, reusing `deprecations::python_repr` for string escaping and
preserving singleton tuple commas. Do not use derived Rust `Debug` as the
source repr.

Do not implement Rust `Hash` for `SourceMap` or a Vec-backed sequence. Expose a
source-specific fallible hash operation using the shared `core::SourceError`
boundary: list-bearing values report `TypeError` with Python's
`unhashable type: list` message; an all-tuple value may hash only when every
nested value is hashable. Hashing reads released snapshots and never runs
under a lock. The numeric hash value is not a cross-process Rust product
contract.

Change `MappingsGenerator.mappings()` itself to return a cloned live sequence
handle, exactly matching Python's live `_mappings` alias. An optional
explicitly named snapshot helper may serve serialization/tests, but the
existing method must not remain a copied nested `Vec`. Updating the existing
Rust test and future source-mapper callers is required. `new_group` and
`new_segment` must mutate the shared list through a short guard, with no
callback under that guard.

## Bounded implementation order

1. Add the private `SourceSequence` type, constructors, kind-aware
   short-read/mutation operations, and focused unit tests for list aliases,
   tuple immutability, nested mapping aliases, and raw segment compatibility.
   Keep the existing `SourceMapError` and VLQ helpers as the error boundary.
2. Convert `SourceMap` to private typed fields with a typed constructor and
   handle getters. Replace the direct Rust fixture literal. Implement custom
   equality and source repr; add tests for kind inequality, live equality and
   repr, frozen field rebinding being unavailable, and no accidental Rust
   `Hash` implementation.
3. Adapt segment encode/decode and mappings serialize/deserialize to consume
   the typed sequence view while retaining raw `Vec<BigInt>`-compatible
   segments. Preserve arbitrary-precision numbers, arbitrary-length
   `encode_segment` inputs, existing accepted VLQ bytes, and existing
   invalid-byte/truncation diagnostics.
4. Move `MappingsGenerator` storage to the nested live sequence handle and
   update its Rust test. Assert that a handle acquired before later
   `new_group`/`new_segment` calls observes those calls. Preserve relative
   state and record the exact pinned source behavior as an active source-order
   frontier: `assert len(seg) >= 1` happens first; with no current group,
   lengths 2/3/6 report missing-group before arity/index access; with a group,
   lengths 2/3 update the column/source state before the missing-index failure,
   and lengths greater than 5 update all five relative state values before
   the final invalid-segment assertion. The current Rust method instead
   rejects every non-1/4/5 length before group/state work. Either implement
   this source-fidelity error/state path in a separately scoped follow-up, or
   leave it explicitly unfixed with tests documenting the current Rust
   boundary; never imply that the normal valid-segment order is equivalent.
5. Preserve `from_json` list-kind construction, null `sourcesContent`, huge
   integer versions, structural round trips, and current JSON error behavior.
   Add the field-kind and alias assertions around the existing seven tests,
   then run the focused sourcemap test and strict lint/format checks.

No experimental source-mapper caller is migrated in this batch: its Rust
modules do not exist. When that frontier starts, `mlir`, both HLO paths, and
Jaxpr must pass typed list handles and consume the live generator handle
without cloning it into a detached mapping value.

## JSON and callback boundaries that remain active

The batch must not narrow or silently claim the JSON contract. The current
`serde_json` boundary already covers the tested structural round trip and
arbitrary-precision version, but the contract still requires investigation of
source `json.loads` permissiveness and default `json.dumps` spelling. In
particular, the following remain explicit active work unless verified by a
separate implementation and fixture:

- insertion key order and default spaces in the returned JSON string;
- escaping/Unicode spelling and supported non-finite numeric behavior;
- source acceptance of bool, float, null, and non-string values before the
  actual codec/access operation fails; and
- the minimal faithful `serde_json`-based value adapter, if needed, without a
  general Python VM or a new dependency.

The typed field constructor may reject values at its Rust type boundary, but
`from_json` must not acquire stricter schema validation merely because the
annotations say `Sequence[str]`. Any JSON adapter work must preserve source
failure phase and error class, and must be planned separately if it exceeds
the existing dependency surface. `to_json` must continue to emit arrays for
both sequence kinds and must not expose Arc/RwLock implementation details.

The exact `new_segment` state/error-order seam is recorded in implementation
step 4. It must remain a separately tested source-fidelity frontier and must
not be changed accidentally as part of the aliasing migration.

## Verification and handoff

The implementation owner should run, at minimum:

- the focused `sourcemap_test` suite, including all existing seven tests and
  the new alias/kind/raw-segment/repr/hash/frozen-field cases;
- strict clippy for the focused test target and the library;
- `cargo fmt --all -- --check`; and
- a diff check proving only the intended SourceMap implementation/tests are
  changed. No Python runtime, Python oracle, native backend, graph refresh,
  or Cargo dependency change is authorized by this plan.

Before this batch is called complete, the owner must report the exact typed
constructor/getter names, the live-handle API shape, the `core::SourceError`
hash mapping, and the JSON behavior actually verified. The source-preservation
requirements above are decisions, not product-choice questions: `mappings()`
is live, raw segment inputs remain accepted, and list hashing is a shared
`TypeError` boundary. The dynamic JSON adapter and the source-fidelity
`new_segment` state/error path remain explicitly active frontiers until their
separately scoped implementations are verified.

This plan deliberately leaves experimental source-mapper passes, arbitrary
sequence providers, exact JSON text, runtime descriptors, and native
pretty-printer integration active. Completing the typed field/alias batch must
not be recorded as full SourceMap or JAX source-mapper coverage.
