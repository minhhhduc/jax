# Core abstract-value and shape contract

Status: source-derived contract for the approved bounded shape/memory slice.
The implementation is limited to `src/_src/core.rs`, its focused tests, and
the seven function-like macro forwards; it does not add a sharding backend, a
tracer implementation, an array representation, or a native adapter.

The source authority is JAX 0.12.1 at
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`; the Rust target is
`src/_src/core.rs` for `jax/jax/_src/core.py`. The canonical working graph
used for this handoff is `jax-v0-12-1-full-working-20261211`, revision
The reference graph remains all active. The current working receipt records
11 cache nodes deactivated (revision prefix `3fb…`); this contract does not
treat that working cache as an all-active graph or as proof that callers are
translated.

## Bounded ownership

The first coherent implementation chunk is deliberately narrower:

1. `canonicalize_shape`, `canonicalize_dim`, and the `_canonicalize_dimension`
   protocol boundary (source lines 2065-2117);
2. `MemorySpace`, `mem_kind_to_space`, and `mem_space_to_kind` (1879-1898,
   2128-2138);
3. focused source-derived tests for the above boundaries.

`AbstractValue` (1781-1859) and `ShapedArray` (2405-2553) remain the next
full-scope contract/implementation tasks. They are specified below so the
shape output is not designed into a dead-end, but this chunk adds neither
class, an identity wrapper, nor a constructor stub.

`typeof`, `shaped_abstractify`, `update_aval_with_sharding`, `get_sharding`,
`get_mat`, `ManualAxisType`, shape-polynomial arithmetic, rank mapping,
tracing, arrays, AD values, Jaxprs, and lowering remain active dependencies.
They must not be replaced by an eager array, a default sharding, a fake tracer,
or a JIT/AD placeholder.

The proposed first implementation should not claim `core.py` complete. The
whole source file remains in scope and the graph node
`file:jax/jax/_src/core.py` remains active.

## Source and graph evidence

The exact source nodes inspected in the canonical working graph are:

| Source symbol | Graph node | Source lines | Relevant relationship |
| --- | --- | ---: | --- |
| `AbstractValue` | `class:jax/jax/_src/core.py#AbstractValue` | 1781-1859 | Base of `ShapedArray`, `Tracer`, `Literal`, `Var`, `Ref`, `AbstractToken`, and `AbstractFuture`. |
| `canonicalize_shape` | `function:jax/jax/_src/core.py#canonicalize_shape` | 2076-2091 | Called by `canonicalize_dim` and `ShapedArray.__new__`; callers include `abstract_arrays.py`. |
| `canonicalize_dim` | `function:jax/jax/_src/core.py#canonicalize_dim` | 2093-2102 | One-dimension wrapper over `canonicalize_shape`. |
| `ShapedArray` | `class:jax/jax/_src/core.py#ShapedArray` | 2405-2615 | Inherits `AbstractValue`; owns shape, dtype, weak type, sharding, manual-axis type, memory space, and layout. |
| `shaped_abstractify` | `function:jax/jax/_src/core.py#shaped_abstractify` | 1923-1947 | Requires type/array/dtype/sharding protocols and must not invoke `__jax_array__`. |
| `typeof` | `function:jax/jax/_src/core.py#typeof` | 1951-1968 | Central tracer/array-to-aval lookup with a large caller frontier. |
| `update_aval_with_sharding` | `function:jax/jax/_src/core.py#update_aval_with_sharding` | 1901-1912 | Uses `NamedSharding`, config trace-key state, and `ShapedArray.update`. |
| `mem_kind_to_space` | `function:jax/jax/_src/core.py#mem_kind_to_space` | 1879-1882 | `pinned_host` maps to Host; every other value maps to Device. |
| `mem_space_to_kind` | `function:jax/jax/_src/core.py#mem_space_to_kind` | 1885-1898 | Device/Host and custom `memory_kind`; unsupported `Any` is an assertion path. |

The graph reports the following direct canonical edges for the bounded slice:
`ShapedArray.__new__ -> canonicalize_shape`,
`canonicalize_shape -> _canonicalize_dimension`,
`canonicalize_shape -> _invalid_shape_error`, and
`ShapedArray -> AbstractValue`. Incoming `AbstractValue` relationships include
the source subclasses above plus consumers in `callback.py`, `hijax.py`,
`linear_util.py`, `pjit.py`, `pmap.py`, `ffi.py`, `ad_checkpoint.py`, and
`compute_on.py`. `typeof` has callers across API, AD, batching, checkify,
custom derivative, dispatch, layout, pjit, shard-map, and metadata paths.
These are dependency-frontier evidence, not permission to implement those
subsystems in this slice.

The configured GitNexus registry had no indexed `jax` repository when this
contract was prepared. The local Rust index is not upstream evidence, and no
GitNexus absence is treated as proof of no caller. Depgraph source chunks and
the checked-out `jax/` source were cross-checked instead. Do not rescan or
mutate graph state from this contract.

## Shared representations

The core contract must reuse existing types:

- `effects::ShapeDim` is the only canonical dimension type. Its current
  `Integer(BigInt)` arm preserves Python's unbounded integer range. Its
  `Symbolic(String)` arm is currently only an explicit string metadata
  adapter; it is not proof that arbitrary JAX symbolic expressions are
  strings. If shape-polymorphic values require typed owner identity, extend
  this shared type with an owner-backed symbolic payload rather than adding a
  second core-shape enum or projecting the original value to a lossy string.
- `dtypes::DtypeResult` is the `ShapedArray` dtype field. Convert it to the
  existing `effects::DtypeValue` only when constructing metadata such as
  `ShapeDtype`; do not add a second erased dtype or a core-local dtype enum.
  `ExtendedDTypeOwner::tangent_dtype` supplies the currently evidenced
  extended-dtype tangent rule.
- Sharding, mesh, manual-axis, and layout values are associated types supplied
  by a provider. No empty sharding, mesh, layout, or array object may be
  fabricated in `core.rs` merely to make a constructor compile.

`ShapedArray` is immutable after construction. Its Rust wrapper may use an
`Arc` identity handle, but source equality/hash semantics remain identity
semantics for interned abstract values. A collection wrapper may provide
pointer identity equality/hash, as `effects::EffectValue` does; it must not
derive structural equality for opaque provider values. A future verified
interner must preserve the source `weak_value_interner` behavior, where equal
metadata returns the same weakly interned object; its key must include every
source field before a `ShapedArray` constructor is implemented.

## Shape and dimension protocol

Python canonicalization first calls `operator.index(dim)`. Only a
`TypeError` from that operation is recoverable; the value is then accepted if
the source `is_dim` protocol recognizes it. A tracer concretization error is
not silently converted into an invalid-shape error. The Rust boundary should
make this distinction explicit:

```text
trait ShapeDimensionInput {
    fn source_index(&self) -> Result<BigInt, ShapeIndexError>;
    fn symbolic_dimension(&self) -> Result<bool, SourceError>;
    fn tracer_concrete_state(&self) -> Result<Option<bool>, SourceError>;
    fn as_shape_dim(&self) -> Result<ShapeDim, SourceError>;
    fn source_repr(&self) -> String;
    fn origin_msg(&self) -> Option<String>;
}

enum ShapeIndexError {
    NotIndexable,                 // the catchable source TypeError case
    TracerIntegerConversion(CoreError),
    Provider(CoreError),
}

trait ShapeArgument {
    fn for_each_dimension(
        &self,
        visit: &mut dyn FnMut(&dyn ShapeDimensionInput),
    ) -> Result<(), ShapeInputError>;
}

fn canonicalize_shape<S: ShapeArgument>(
    shape: &S,
    context: &str,
) -> Result<Vec<ShapeDim>, CoreShapeError>;

fn canonicalize_dim<D: ShapeDimensionInput>(
    dim: &D,
    context: &str,
) -> Result<ShapeDim, CoreShapeError>;
```

The traits are protocols, not duplicate shape representations. Primitive
implementations must include `BigInt`, all supported signed and unsigned
integer types, and `bool`; `bool` follows Python's `operator.index`
semantics (`False -> 0`, `True -> 1`). Signed values, including negative
values, are canonicalized without a positivity check because this source
function does not reject them. A later array/sharding validator owns any
non-negative or divisibility rule.

`ShapeArgument` must treat one scalar integer (including `bool`) as a
one-element shape, while sequences are iterated once in order. Sequence
iteration failures and dimension `NotIndexable` failures become the source
`TypeError` family. A `String` is not symbolic merely because
`ShapeDim::from(String)` exists; it is invalid unless a symbolic-dimension
provider explicitly implements the protocol. A symbolic object is accepted
only when `symbolic_dimension()` succeeds. The provider must preserve stable
symbol identity/equality; it must not use lexical ordering as a substitute.

The source predicates behind that protocol are precise: `is_symbolic_dim(v)`
checks for a non-null `dimension_as_value` attribute; `is_constant_dim(d)`
returns false for a non-concrete `Tracer`, otherwise tries `operator.index(d)`;
`is_dim(v)` is their OR. The Rust provider must preserve this distinction:
`dimension_as_value` is not an invitation to call or evaluate a symbolic
expression, and a non-concrete tracer must not become a constant merely because
it has a displayable name. The source `is_constant_dim` catches failures while
probing the predicate, whereas `_canonicalize_dimension` only catches the
`TypeError` from its initial `operator.index` attempt; those error boundaries
must remain separate.

The source error hierarchy is also significant: `JAXTypeError` subclasses
Python `TypeError`, and `ConcretizationTypeError` plus
`TracerIntegerConversionError` subclass `JAXTypeError`. Therefore the initial
`__index__` failure from either tracer class is caught by
`_canonicalize_dimension`; after `is_dim` rejects the value,
`canonicalize_shape` emits the plain invalid-shape `TypeError` while retaining
the caught error as handler context. It is not an explicit `Error::source()`
cause because the source raises outside the `except` block without `from`.
An initial non-`TypeError` failure propagates unchanged. A failing
`dimension_as_value` attribute probe is not swallowed by
`is_dim`; only the later `operator.index` probe inside `is_constant_dim` has
the source's broad swallow behavior.

The source retries the original dimension object after the initial
`operator.index` `TypeError`. If that second probe succeeds, the return value
is still the original object, not the second probe's integer. The Rust
dimension protocol therefore needs an owner-backed `ShapeDim` payload for
that case; a display string is not a valid replacement. `canonicalize_shape`
must iterate a shape once for canonicalization, stop at its first error, and
then iterate the same shape again for the source `any(...)` tracer-origin
check and (when applicable) the origin-message loop. One-shot/generator
providers must retain those state transitions; an eager collector or a
callback that continues after an error changes source behavior.

The implemented shared-type extension is one enum, not a second core shape
type. Existing `Symbolic(String)` remains the named metadata arm:

```text
enum ShapeDim {
    Integer(BigInt),
    Symbolic(String),                 // existing explicit metadata adapter
    Owned(OwnedDimensionValue),       // typed source owner and behavior
}

trait DimensionOwner: Any + Debug + Send + Sync {
    fn source_index(&self) -> Result<BigInt, DimensionOwnerError>;
    fn symbolic_dimension(&self) -> Result<bool, DimensionOwnerError>;
    fn tracer_concrete_state(&self) -> Result<Option<bool>, DimensionOwnerError>;
    fn class_identity(&self) -> ClassIdentity;
    fn value_eq(&self, other: &dyn DimensionOwner) -> bool;
    fn value_hash(&self) -> u64;
    fn source_repr(&self) -> String;       // display only, never equality/hash
}
```

`OwnedDimensionValue` retains the original `Arc`, class identity, equality/hash
callbacks, source representation, and protocol behavior across
canonicalization. It is downcastable for provider access and is never reduced
to `source_repr`. `Symbolic(String)` is kept solely for existing explicit
metadata callers and must not encode arbitrary symbolic expressions.
`ShapeComparisonProvider` remains the fallible owner of symbolic ordering;
the default provider considers equal owners equal only when class and value
equality agree, and never invents lexical ordering.

The invalid-shape diagnostic starts with the source text:

```text
Shapes must be 1D sequences of concrete values of integer type, got <shape>.
```

When `context` is nonempty it is appended as ` <context>.`. If a rejected
dimension is a non-concrete tracer of `ShapedArray` type, append the source
suggestion about `static_argnums` or applying `jit` to a smaller subfunction,
then append each available `_origin_msg()` from the tracer-origin provider.
The error retains the original source class and origin chain:

```text
CoreShapeError::InvalidShape {
    rendered_shape: String,
    context: String,
    tracer_origins: Vec<String>,
    handler_context: Option<SourceError>, // Python context, not Error::source()
}
CoreError::TracerIntegerConversion { value: ValueOrigin, source: ... }
CoreError::Concretization { value: ValueOrigin, function: ConcretizationFunction, source: ... }
```

Do not stringify an opaque tracer and then continue, coerce a float through a
Rust cast, clamp negative or oversized values, or replace a symbolic dimension
with a sentinel integer. `ShapeIndexError::TracerIntegerConversion` must
remain distinguishable from a normal invalid-shape `TypeError`.

## Memory-space contract

The source enum has exactly `Device`, `Host`, and `Any`. Its standard display
forms are `MemorySpace.Device`, `MemorySpace.Host`, and `MemorySpace.Any`.
`Any` is a source marker but is not convertible by `mem_space_to_kind`; the
Rust helper returns a typed invalid-memory-space error carrying the source
assertion origin rather than panicking across an API boundary.

```text
enum MemorySpace { Device, Host, Any }

fn mem_kind_to_space(kind: Option<&str>) -> MemorySpace;
fn mem_space_to_kind(space: &dyn MemorySpaceValue)
    -> Result<String, CoreError>;
```

`mem_kind_to_space(Some("pinned_host"))` is Host; `None` and every other
string are Device. The source also accepts a custom memory-space object with a
`memory_kind` property. Preserve that as a provider protocol (with its source
error and lifetime), not as a string-only field. `Device` maps to `"device"`
and `Host` to `"pinned_host"`; custom providers return their exact kind.

## AbstractValue contract

`AbstractValue` is a source class, not an alias for `ShapedArray` and not an
array storage type. The first Rust form should use an object-safe trait plus a
source-identity handle:

```text
trait AbstractValue: Debug + Send + Sync {
    fn is_high(&self) -> bool { false }
    fn to_tangent_aval(&self) -> Result<AbstractValueRef, CoreError>;
    fn to_ct_aval(&self) -> Result<AbstractValueRef, CoreError>;
    fn at_least_vspace(&self) -> Result<AbstractValueRef, CoreError>;
    fn update_weak_type(&self, weak_type: bool) -> AbstractValueRef;
    fn update_manual_axis_type(&self, mat: &dyn ManualAxisValue) -> AbstractValueRef;
    fn strip_weak_type(&self) -> AbstractValueRef;
    fn normalize(&self) -> AbstractValueRef;
    fn update(&self, update: &AvalUpdate) -> Result<AbstractValueRef, CoreError>;
    fn lo_ty(&self) -> Vec<AbstractValueRef>;
    fn lower_val(&self, value: &dyn ValueProtocol) -> Result<Vec<ValueRef>, CoreError>;
    fn raise_val(&self, values: &[ValueRef]) -> Result<ValueRef, CoreError>;
    fn str_short(&self, short_dtypes: bool, mesh_axis_types: bool) -> String;
    fn leading_axis_spec(&self) -> usize { 0 }
    fn source_eq(&self, other: &dyn AbstractValue) -> bool;
    fn source_hash(&self) -> u64;
}
```

The exact associated provider types may be chosen by root, but the source
defaults are fixed: base tangent/cotangent and `update` operations return a
typed `NotImplemented` error with the source operation name; `at_least_vspace`
delegates to tangent; weak stripping delegates to `update_weak_type(false)`;
`normalize` delegates to stripping; `lo_ty` returns the receiver; and
`leading_axis_spec` returns zero. `lower_val`/`raise_val` are identity and
single-value operations only when the value protocol supplies the required
arity. They must not accept `Any` and silently manufacture values.

The source base class has no value-based `__eq__` or `__hash__`. The Rust
handle therefore uses allocation identity by default. A concrete subclass may
provide a source projection, but its equality and hash must obey the same
contract; a structural Rust derive is not an acceptable default. Rank
mapping, sharding, `vspace_add`, `raise_val2`, and `lower_val2` are provider
frontiers until mapped-aval, tree-flattening, AD-value, and sharding providers
exist.

## ShapedArray contract

The metadata fields are the source fields, with no array buffer:

```text
struct ShapedArray<M: CoreMetadataProvider> {
    shape: Vec<ShapeDim>,
    dtype: DtypeResult,
    weak_type: bool,
    sharding: M::Sharding,
    manual_axis_type: M::ManualAxisType,
    memory_space: MemorySpaceValue,
    layout: M::Layout,
}
```

The proposed provider seam is deliberately explicit:

```text
trait CoreMetadataProvider {
    type Sharding: Clone;
    type ManualAxisType: Clone;
    type Layout: Clone;

    fn empty_sharding(&self, ndim: usize) -> Result<Self::Sharding, CoreError>;
    fn normalize_sharding(
        &self, sharding: &Self::Sharding, shape: &[ShapeDim],
        config: &dyn CoreConfigProvider,
    ) -> Result<Self::Sharding, CoreError>;
    fn empty_manual_axis_type(&self) -> Self::ManualAxisType;
    fn normalize_manual_axis(
        &self, mat: &Self::ManualAxisType, mesh: &dyn MeshValue,
        config: &dyn CoreConfigProvider,
    ) -> Result<Self::ManualAxisType, CoreError>;
    fn sharding_mesh(&self, sharding: &Self::Sharding) -> &dyn MeshValue;
    fn cotangent_sharding(
        &self, sharding: &Self::Sharding,
    ) -> Result<Self::Sharding, CoreError>;
    fn cotangent_manual_axis(
        &self, mat: &Self::ManualAxisType,
    ) -> Result<Self::ManualAxisType, CoreError>;
}
```

The constructor canonicalizes shape first, preserves the `DtypeResult`
without an eager x64 rewrite, and then follows the source branch:

- with no sharding, request `empty_sharding(ndim)` and require the supplied
  manual-axis value to be provider-empty;
- with sharding, call `normalize_sharding` and then
  `normalize_manual_axis` against its mesh;
- validate that sharding spec rank equals `ndim`, its mesh is an
  `AbstractMesh`, every partition divides its dimension, and a sharding
  `memory_kind` is rejected because memory transfer belongs to `device_put`;
- retain the supplied memory space and layout after provider validation.

No constructor branch may silently create `NamedSharding`, `PartitionSpec`,
`AbstractMesh`, `ManualAxisType`, `AutoLayout`, or an array buffer. The
provider must expose the source empty values and validation operations.

`update` takes optional field updates and preserves every omitted field. It
re-enters the constructor so shape, sharding, manual-axis, and memory-space
validation is not bypassed. `ndim` is `shape.len()`. `_len` returns the first
dimension or the source `TypeError("len() of unsized object")` for rank zero;
it does not force a `usize` conversion.

`update_weak_type(false)` returns the same identity when already false. For a
weak value it returns an interned/cached equivalent with only weak type
changed; the cache must include shape, dtype, sharding, manual-axis, memory
space, and layout. `strip_weak_type` returns the receiver when already strong.
`update_manual_axis_type` normalizes through the sharding mesh and returns the
receiver when the provider returns the existing identity.

Tangent/cotangent behavior is source-defined but provider-dependent:

- builtin non-inexact dtypes map to the existing `DType::Float0` metadata;
  inexact builtins retain their dtype;
- `ExtendedDType` uses its owner-provided tangent dtype, not its display name;
- tangent preserves shape, weak type, sharding, manual-axis type, memory space,
  and layout;
- cotangent uses the same tangent dtype, provider `cotangent_sharding`, and
  provider `cotangent_manual_axis` (`to_ct_mat` source semantics).

The source conversion slots (`_bool`, `_int`, `_float`, `_complex`, `_hex`,
`_oct`, `_index`) are not implicit Rust casts. Expose them only through the
tracer/concretization provider, preserving `TracerBoolConversionError`,
`TracerIntegerConversionError`, and `ConcretizationTypeError` origins and the
source `suggest_astype` context.

## Configuration, mesh, sharding, and value frontiers

The existing `config::NativeConfigProvider` is the storage boundary; core
must not read it as if it were a closed boolean store. A typed core facade is
required before sharding normalization is implemented:

```text
trait CoreConfigProvider {
    fn remove_size_one_mesh_axis_from_type(&self) -> Result<bool, CoreError>;
    fn check_vma(&self) -> Result<bool, CoreError>;
}
```

This facade must obtain live values through the config provider and preserve
provider errors. It must not hard-code either flag or create a second TLS/global
state. `update_aval_with_sharding`, `get_sharding`, and `get_mat` use the first
flag in cache keys and size-one-axis filtering; VMA operations use the second.
Other `core.py` config reads (`enable_checks`, tracer-leak checks,
`auto_pcast`, debug options, and so on) remain outside this bounded chunk.

The mesh provider must distinguish an `AbstractMesh` from a concrete runtime
mesh and expose axis types, sizes, manual axes, and axis-name ordering. The
sharding provider must expose normalized `PartitionSpec`, divisibility, mesh
memory-kind, and cotangent-spec operations. A missing provider is an explicit
`ProviderUnavailable`/`NotConnected` error, never an empty default.

The tracer/value provider must expose:

- `to_concrete_value` and `is_concrete` without forcing an unknown tracer;
- `dimension_as_value`/symbolic-dimension recognition;
- `__index__`-equivalent conversion and source error classes;
- origin messages for invalid-shape diagnostics; and
- value flatten/unflatten for `raise_val2`/`lower_val2`.

The array/type registry required by `typeof` and `shaped_abstractify` must
preserve exact-type and MRO lookup order, existing `AbstractValue` passthrough,
duck-typed `dtype`/shape handling, weak-type metadata, and the source refusal
to invoke `__jax_array__`. It is a later slice; no Rust array placeholder is
authorized here.

## Ready versus unsupplied

Ready and implemented in the approved first chunk:

- `MemorySpace` and the two memory-kind helpers;
- `ShapeDimensionInput`/`ShapeArgument` adapters for Rust primitives and
  provider-issued symbolic/tracer values;
- exact shape canonicalization and source error formatting.

Deferred and not supplied by the current repository:

- the live typed config facade over `NativeConfigProvider`;
- mesh/abstract-mesh, sharding, partition-spec, manual-axis, and layout
  providers;
- tracer/index/symbolic/concretization and origin-message protocols;
- array dtype/shape registry for `typeof` and `shaped_abstractify`;
- value flattening and AD `vspace_add`/tangent value providers;
- source-compatible interning and cache trace-context keys; and
- native/backend ownership for runtime sharding and memory spaces.

`AbstractValue` and `ShapedArray` stay active even though their proposed
interfaces are recorded below; no placeholder type is authorized to satisfy
their callers.

No default config, empty sharding, eager value, fake tracer, fake array, JIT
fallback, or C++ algorithm rewrite is part of this contract.

The approved first chunk also exposes function-like macro forwards in
`src/macros/_src/core.rs` for `is_symbolic_dim`, `is_constant_dim`, `is_dim`,
`canonicalize_shape`, `canonicalize_dim`, `mem_kind_to_space`, and
`mem_space_to_kind`. They call the canonical functions directly and do not
duplicate protocol logic.

## Decorator and cache lookup

The required lookup in `docs/migration/decorator-macro-map.md` found no
verified Rust macro for the private source decorators used here:
`@immutable`, `@weak_value_interner`, and `@cache(...)` on
`update_aval_with_sharding`/`_empty_sharding`. They are source-specific
immutability, weak interning, and cache mechanisms, not permission to invent a
general decorator macro. The future Rust implementation should use explicit
source-specific mechanisms and update the map only after executable evidence.
No decorator support is claimed by this document.

## Source-derived checks for the next implementation

The focused Rust checks should be translated without Python or a Python oracle:

1. scalar `int`, scalar `bool`, signed/unsigned values, and a `BigInt` larger
   than 64 bits; preserve `False -> 0`, `True -> 1`, negative values, and
   arbitrary precision;
2. ordered sequences, empty sequences, mixed concrete/symbolic dimensions,
   symbolic dimensions accepted only through the protocol, and strings/floats
   rejected as dimensions;
3. non-concrete tracer `__index__`, `TracerIntegerConversionError`, origin
   messages, context text, and exact invalid-shape wording;
4. `canonicalize_dim` equivalence to one-element shape canonicalization;
5. all `MemorySpace` mappings, custom memory-kind provider, `Any` rejection,
   and `None`/unknown memory-kind mapping to Device;
6. base `AbstractValue` defaults, typed `NotImplemented` errors, identity
   equality/hash, `strip_weak_type`/`normalize`, singleton `lo_ty`, and
   leading-axis zero;
7. `ShapedArray` rank, dtype result identity, weak-type update identity,
   omitted-field preservation, provider-required empty sharding, and no
   constructor-side x64 rewrite;
8. provider validation for spec rank, non-abstract mesh, divisibility,
   sharding memory kind, manual-axis type, cotangent sharding, and config
   provider errors; and
9. concrete-only size products and rank-zero `_len`, with symbolic size and
   all tracing/array abstractification cases explicitly deferred until their
   providers exist.

## Root decisions requested before code

1. Approve the two protocol traits (`ShapeDimensionInput` and
   `ShapeArgument`) or choose an equivalent adapter without introducing a
   duplicate shape representation.
2. Choose whether `ShapedArray` is generic over `CoreMetadataProvider` or uses
   an approved erased provider handle; either choice must keep sharding/mesh/
   layout values opaque and live.
3. Confirm the typed `CoreConfigProvider` facade and its error conversion over
   `config::NativeConfigProvider`.
4. Confirm whether custom memory spaces are represented by an erased
   `MemorySpaceValue` provider or deferred until the memory/native boundary.
5. Confirm the source-identity handle pattern for `AbstractValue` and the
   interning key before exposing `Eq`/`Hash` to callers.

The remaining questions are for the later `AbstractValue`/`ShapedArray`
slice. The current handoff is one implemented metadata chunk, not an
unlimited Jaxpr, tracing, sharding, or AD design.
