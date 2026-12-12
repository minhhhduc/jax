# Core shape owner bridge handoff

Owner: `core_shape_contract_luna`

This handoff records the approved extension of the existing shared
`effects::ShapeDim`. `Integer(BigInt)` and `Symbolic(String)` remain unchanged
for existing callers. `Owned(OwnedDimensionValue)` is the typed, behavior-
bearing source-dimension arm used when JAX accepts an object after an initial
`operator.index` `TypeError`.

`OwnedDimensionValue` retains an `Arc<dyn DimensionOwner>`, class identity,
value equality/hash callbacks, source representation, and all protocol
callbacks (including typed `Any` access for provider downcasts). The original
Arc can be cloned through `owner_arc`; Display is diagnostics only.
Recanonicalizing an owned result calls
the same owner again; it does not stringify the value or reuse the fallback
error. The default `ShapeComparisonProvider` treats equal owners as equal only
when their class and value semantics agree; it returns unavailable ordering
for unknown owner pairs.

`DimensionOwner` is `Any + Debug + Send + Sync` because the shared effects
metadata can cross its existing synchronization boundary. The core input
adapters themselves do not impose `Send` on borrowed primitive providers.
Owner failures have a small effects-local class enum and are mapped to core's
source error hierarchy without a module cycle.

Verification includes an atomic stateful owner: probe one raises `TypeError`,
probe two succeeds and returns the original owner, and recanonicalizing that
owner invokes probe three and returns `Integer(7)`. Tests also cover equal
payloads with the same display but different classes, hash agreement for
equivalent values, ptr identity, downcast access, and seven direct macro
facades. The focused target passes 13/13.

This does not implement `AbstractValue`, `ShapedArray`, interning, tracing,
arrays, sharding, mesh/config/native providers, or AD. No graph/index state or
Cargo metadata is changed.
