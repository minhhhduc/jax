# Dataclass attribute macro: bounded source contract

Status: research contract only. No production implementation is claimed by
this document. The intended source authority is JAX 0.12.1 at
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`; the relevant decorator sites are
`jax/_src/source_info_util.py:100`, `jax/_src/sourcemap.py:36`,
`jax/_src/core.py:734,2827,3536`, `jax/_src/effects.py:66`, and
`jax/_src/util.py:666`.

The Python dataclass contract used here is the Python 3.12 documentation:
[dataclasses](https://docs.python.org/3.12/library/dataclasses.html). The
decorator signature is
`init, repr, eq, order, unsafe_hash, frozen, match_args, kw_only, slots,
weakref_slot`; it examines annotated fields in declaration order and returns
the class, except that `slots=True` creates a replacement class. Generated
methods, field defaults, `ClassVar`/`InitVar`, keyword-only fields, and
`__post_init__` are part of the source behavior, not merely annotations.

## Source inventory and Rust boundary

| Source class | Decorator/fields | Current Rust mapping | Macro disposition |
| --- | --- | --- | --- |
| `NameStack` | `frozen=True, slots=True`; `stack` defaults to `()`; no custom generated-method override | `source_info_util::NameStack`; private `Vec<NameStackEntry>`, manual source repr, `Eq`, `Hash`, and `Default` | Apply with `init`, `eq`, `hash`, and `repr` preserved. The macro must not duplicate the existing constructor or identity/value implementations. |
| `SourceMap` | `frozen=True, slots=True`; five required fields; no custom methods | `sourcemap::SourceMap`; manual JSON parser/serializer and value equality, but fields are currently `pub` | First privatize the Rust fields and add read-only getters (updating direct struct-literal callers/tests), then apply the macro with a generated typed constructor and source-repr path. A frozen macro must diagnose public fields; it may not call a mutable public field frozen. Do not derive `Hash`: source sequence fields are commonly Python lists and therefore unhashable. Keep `from_json`/`to_json` and `SourceMapError` unchanged. `sources_content: Sequence[str]` is represented as `Vec<Option<String>>` because source JSON admits null entries. |
| `GenericEffect` | `frozen=True, slots=True`; required `prim`; no Python override | `core::GenericEffect`; `Primitive` identity equality/hash and custom repr are intentional | Generate no equality, hash, repr, or constructor replacement. Existing manual implementations preserve `Primitive` allocation identity even when its mutable name changes. |
| `ErrorEffect` | `eq=True, frozen=True, slots=True`; `error_type`, `shape_dtypes`; custom `__lt__`, wrapped by `total_ordering` | `effects::ErrorEffect`; manual equality/hash/debug/display and source ordering projection | Verified source path is `effects.py:66-75`, registered at `:147-150`, imported/constructed by `checkify.py:93-202`, and sorted in `checkify.py:267`. Preserve all existing methods. A generic field-tuple `Ord` implementation would be wrong because source ordering compares stringified error type and `(shape, dtype)` keys. |
| `NamedAxisEffect` | `frozen=True, slots=True`; required `name` | No bounded Rust counterpart yet | Inventory only; do not claim the full class or effect registration from a macro attribute. |
| `bint` | `frozen=True, slots=True`; required `bound`, subclass of `ExtendedDType` | No bounded equivalent of the Python dtype subclass | Active dtype/native frontier; no fake macro mapping. |
| `Either` | `frozen=True`, no slots; required `is_right`, `val`, custom `Left(...)`/`Right(...)` repr | No bounded Rust counterpart | Active utility/runtime frontier. Its custom repr is evidence that a marker-only dataclass attribute is insufficient. |

The current Rust `NameStack`, `GenericEffect`, and `ErrorEffect` are already
the source-specific implementations that a reusable macro must coexist with.
For example, `GenericEffect` compares the identity-bearing `Primitive`, not a
field-derived name, and `NameStack` prints Python-shaped tuple/entry reprs.
The macro must never replace those implementations with ordinary Rust derives.

The source inventory also contains dataclasses that are not this bounded
slice: `bint`, `NamedAxisEffect`, and many classes in Pallas, export,
debugger, and state modules. They require their own field/runtime/native
contracts.

The current Rust `SourceMap` literal in `tests/sourcemap_test.rs:67` and any
other direct field construction must migrate together with field
privatization; adding a frozen attribute without that migration would leave a
public assignment escape hatch and would not be source-faithful.

## Exact behavior to preserve

### Construction and fields

The generated `__init__` accepts fields in declaration order, evaluates a
`default_factory` once per construction, and rejects a required field after a
defaulted field (including inherited fields). `ClassVar` and `InitVar` are
not stored dataclass fields; `InitVar` is passed to `__post_init__`. The Rust
adaptation must retain the actual declared Rust field types and enforce
read-only frozen access. A `frozen=true` input with any public mutable field
must be a compile-time macro error unless the macro emits a genuinely
read-only representation; merely omitting setters is not enough because Rust
callers can assign a `pub` field directly. The SourceMap migration therefore
requires private storage plus typed getters before it can select frozen=true.
The macro must not execute a getter or factory during attribute expansion.

The first reusable expansion should support explicit field attributes:

```rust
#[jax_dataclass(default = const_expr)]
field: T,
#[jax_dataclass(default_factory = path)]
other: U,
```

Python evaluates a plain `default=expr` while the class body/decorator is
executed, once, and stores that object as the shared default. A
`default_factory` is called once per instance. Consequently, the first Rust
slice may accept `default = const_expr` only for a proven immutable/value
representation whose sharing is unobservable, and may accept
`default_factory = path` for per-instance construction. It must diagnose or
leave active arbitrary runtime expressions, shared mutable defaults, and
hashable-but-identity-sensitive objects; evaluating an arbitrary expression
inside every generated constructor is not Python-equivalent. No global erased
registry or forced `Send + Sync` storage is permitted.

A generated `new(required fields...)` uses only the approved constant defaults
and factories; a generated `with_all(all fields...)` is the explicit all-field
constructor. This avoids pretending that Rust has Python's optional-argument
overloading. Existing source-specific constructors can opt out with
`init = preserve`; this is required for `NameStack`, `GenericEffect`, and
`ErrorEffect`.

The macro must preserve the original struct item exactly once and generate
only the requested associated functions/trait implementations. No global
field registry, erased value map, or runtime Python object is permitted.

### Equality, ordering, hash, and representation

Python-generated equality compares the field tuple only when the two operands
have the identical class. Rust's static type supplies the latter condition;
the generated implementation therefore compares fields in declaration order.
Generated `Hash` is permitted only when the source field protocol is proven
hashable for every included field. Rust's `Vec<T>: Hash` does not establish
Python hashability: Python lists are unhashable, and Python dataclass hashing
must raise accordingly rather than silently making a list-bearing object
hashable. Therefore `hash = derive` is rejected for SourceMap and any other
field set containing source-unhashable sequences; it is not selected merely
because Rust trait bounds happen to compile. `order=true` is valid only with
equality and generates lexicographic Rust ordering; it is not a substitute
for a source-specific comparator.

`repr = rust_debug` may generate an ordinary Rust `Debug` implementation for
Rust-only diagnostics, but it is not Python `__repr__`: braces, `Some(...)`,
double-quoted strings, and Rust container spelling are observably different.
`repr = source` must instead generate a `source_repr`/display path using
field-level source-repr providers, or the class must select
`repr = preserve` and retain a verified manual implementation. SourceMap's
plain Python dataclass repr is therefore not complete until its exact
`SourceMap(version=..., sources=..., sources_content=..., names=...,
mappings=...)` representation is implemented; an ordinary Rust Debug derive
does not close that gap. Explicit custom `PartialEq`, `Hash`, `Debug`,
`Display`, or ordering implementations must be declared as preserved options;
the proc macro cannot safely discover inherent impls located in another module
and must diagnose contradictory generation options rather than emit duplicate
impls.

The option matrix is intentionally explicit:

```text
init = generated | preserve
eq = derive | preserve | none
hash = derive | preserve | none
repr = rust_debug | source | preserve | none
order = derive | preserve | none
frozen = true | false
slots = true | false
```

`unsafe_hash` is not an unsafe Rust operation; if needed it means explicit
`hash = derive` despite mutable Rust storage, and must be rejected for a
source class whose equality/hash contract is preserved manually. Generated
ordering with `eq = none`, duplicate generation, or incompatible hash options
is a compile-time macro error. `order = preserve` generates no ordering and
is valid with `eq = none`, like Python's custom ordering methods when
`order=False`. `frozen` makes the generated data path immutable:
the macro emits no setters and rejects public mutable fields (or requires a
genuinely read-only generated view). It cannot reproduce Python's runtime
`FrozenInstanceError` for dynamic assignment; callers get Rust's
compile-time/private-field failure. This is a representation rule, not a
documentation convention.

`slots=true` is a truthful Rust adaptation: a Rust struct has fixed fields and
no Python `__dict__`, so arbitrary attribute insertion is unavailable. It does
not claim Python's replacement-class identity, slot inheritance suppression,
or `weakref_slot`; those remain active until a runtime object model exists.

### Custom overrides and source errors

Existing methods win over generated methods exactly as in Python, but the
Rust macro needs an explicit `preserve` option because a proc macro on an
`ItemStruct` cannot inspect unrelated inherent impl blocks. `GenericEffect`
and `ErrorEffect` are the critical tests: generated field-derived equality,
hash, debug, or ordering must be absent, while their existing constructors
and source behavior remain callable.

Generated constructors do not invent Python exceptions. The source classes in
this slice have no constructor validation beyond field/default evaluation.
`SourceMap::from_json` remains the fallible operation and retains its exact
error class/message behavior. A future macro option for a fallible builder
must carry the existing `SourceError`/source-specific error rather than
returning a generic `Result<(), _>` and silently changing diagnostics.

Frozen construction may initialize private fields internally, analogous to
Python's `object.__setattr__` during a frozen dataclass initializer. It must
not expose a post-construction mutation escape hatch. Interior mutability or
identity-bearing `Arc` fields remain the field's own contract and are not
flattened by derives. A source field whose value is mutable or shared cannot
be made faithful merely by wrapping it in a Rust `Clone` default.

## Minimal reusable expansion

The implementation belongs in `jax-macros/src/lib.rs`, using the existing
`syn`, `quote`, and `proc_macro_crate` infrastructure. The attribute should
emit:

1. the original named-field struct unchanged;
2. a typed `new` and `with_all` only for `init = generated`, with required and
   approved constant/factory defaults in source order; class-time constants
   are not reevaluated per instance and factories are called exactly once per
   instance;
3. only the explicitly requested, source-proven `PartialEq`/`Eq`, `Hash`,
   source-repr/Debug, and
   `PartialOrd`/`Ord` implementations, with compile-time bounds derived from
   the actual fields; and
4. no runtime metadata registration. A later, separately requested `replace`
   expansion may generate a per-type update/builder struct, but a generic
   `dataclasses.replace(self, **kwargs)` reflection API is not part of this
   slice.

The macro facade/re-export belongs in the existing macro module paths, not in
Cargo or a new dependency. Candidate application sites are
`src/_src/sourcemap.rs` for generated SourceMap construction/value traits and
the existing source-specific modules (`source_info_util.rs`, `core.rs`, and
`effects.rs`) with `init/eq/hash/repr/order = preserve` where manual behavior
already exists. The macro must not modify the bodies of `NameStack`,
`GenericEffect`, or `ErrorEffect` methods merely to make the attribute fit.

This is meaningful code generation even when a bounded class selects
`preserve`: a future private-field SourceMap migration exercises generated
construction and equality/source-repr code, while the other classes exercise
the collision-safe preservation path. SourceMap is not closed by an
attribute marker: its field privacy, exact repr, and source-hashability remain
explicit implementation work. A pure identity marker or an attribute that
only validates option spelling is not acceptable.

## Caller audit and intentionally unclaimed reflection

The pinned tree uses `dataclasses.replace` broadly (for example in
`checkify.py`, `callback.py`, Pallas, export, state, and lowering code), and
uses `dataclasses.fields` in `tree_util.py` and Pallas interpreters. It uses
`dataclasses.asdict` in Pallas and export-facing paths. The direct bounded
classes above are not a generic reflection consumer: `NameStack` has explicit
source methods/constructors, `SourceMap` has JSON methods, and effects use
typed constructors and set registration. Therefore this slice must not claim
that a Rust attribute can satisfy arbitrary `fields`, `asdict`, or
`replace` calls across the repository. In the checked `checkify.py` path,
`dataclasses.replace` at line 286 applies to the enclosing `Error` dataclass,
not to `effects.ErrorEffect`; `ErrorEffect` is constructed at lines 105-174,
used as a key in `_pred/_code/_payload` at lines 199-202, and sorted by
`_add_placeholder_effects` at line 267. This confirms that preserving its
hash/equality/order path is a real consumer requirement, not an assumed
decorator mapping.

The following remain active frontiers:

- Python class replacement/identity for `slots=True`, `__dict__`, weakrefs,
  dynamic attributes, and inherited slots;
- exact `repr` dispatch and arbitrary user overrides outside explicitly
  preserved Rust implementations;
- `ClassVar`, `InitVar`, `__post_init__`, `kw_only`, `match_args`, and generic
  field reflection until a typed Rust representation and call sites require
  them;
- recursive `asdict` deep-copy semantics and generic `replace` kwargs;
- Python runtime exception timing for frozen assignment/default failures;
- the remaining dtype/effect/native classes and any erased callback or native
  ABI not already present in the Rust source.

These are not reasons to reduce the macro to a no-op. They are boundaries for
the first complete source-shaped classes.

## Owned implementation and verification plan

Implementation ownership is bounded to `jax-macros/src/lib.rs`, the existing
macro facade module(s), and the source modules that opt into the attribute;
no Cargo/dependency or global registry change is needed. Add focused tests in
`tests/dataclass_macro_test.rs` plus compile fixtures for:

- valid named-field structs, defaults/factories, generic structs, explicit
  lifetimes, private fields, and `frozen`/`slots` options;
- generated constructor field order, class-time immutable defaults, and
  exactly-once per-instance factories;
- frozen public-field diagnostics, private storage/read-only getters, and
  same-type equality/order behavior;
- source-proven hash acceptance/rejection (including sequence fields that are
  Rust-`Hash` but Python-unhashable) and exact source-repr output versus
  ordinary Rust `Debug`;
- `init/eq/hash/repr/order = preserve` on manual `NameStack`,
  `GenericEffect`, and `ErrorEffect` implementations;
- duplicate/conflicting options, invalid default ordering, missing trait
  bounds, and duplicate generated impl diagnostics;
- source-specific `SourceMap` JSON success/error regressions and unchanged
  `NameStack`/effect identity, repr, and ordering tests.

The candidate is complete only when the focused macro tests, the existing
source-info/sourcemap/core/effects regressions, strict Clippy, and formatting
pass. No test may use a Python oracle or claim dynamic dataclass reflection.
The canonical decorator map should be updated only after an implementation
and independent review establish these bounded semantics.
