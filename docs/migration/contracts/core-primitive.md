# Core Primitive contract

Status: source-derived implementation handoff for the next real primitive
slice. This document specifies pinned JAX behavior and dependency boundaries;
it does not implement a primitive, eager arrays, a tracer, or a registry.

Source authority is JAX 0.12.1 at
f89b64d60e936e8612f15d8d5dd0c0003d5007fb, especially
jax/jax/_src/core.py:611-744. The Rust target is src/_src/core.rs. The
existing PrimitiveProvider/PrimitiveRef is an identity-bearing IR storage seam;
it is not a primitive evaluator.

## Scope and non-goals

The smallest coherent real slice contains:

1. An identity-bearing Primitive handle with the six source defaults.
2. Replacement storage for impl, abstract evaluation, effectful abstract
   evaluation, generic effectful abstract evaluation, and custom trace binding.
3. Exact default failures and registration return identity.
4. Ordered keyword-parameter forwarding.
5. bind/bind_with_trace dispatch with trace restoration on every exit path.
6. _effect_free_abstract_eval, GenericEffect, and
   _generic_effectful_abstract_eval using the existing effects model.
7. Focused tests for identity, replacement, ordering, diagnostics, and effects.

It does not implement dtypes.canonicalize_value, typeof, arrays, Tracer,
sharding/mesh resharding, Jaxpr evaluation, lowering, AD, batching, or a
numerical fallback. Returning an input, intermediate value, or fabricated aval
to make bind run is not a Primitive implementation.

## Evidence and graph binding

The upstream GitNexus repository is jax, sourced from the local jax/ checkout,
indexed at the pinned commit. The preserved local receipt records 1,816 files,
65,337 nodes, and 170,934 edges; FTS was disabled. The project Rust index is a
separate rust-jax slot and is not upstream evidence. The project-local depgraph
full-scope names identify an immutable all-active reference and a mutable working
graph with verified bounded deactivations; their recorded source metadata and
current states must be rechecked before graph status operations. This contract makes
no graph mutation or index refresh.

The direct source and targeted inventory establish this frontier:

| Upstream symbol/file | Rust mapping | Role |
| --- | --- | --- |
| jax/_src/core.py::Primitive | src/_src/core.rs::Primitive | identity, defaults, callback replacement, bind |
| _effect_free_abstract_eval | source-shaped core helper | (aval, no_effects) wrapper |
| GenericEffect | core/effects provider | primitive-identity effect value |
| _generic_effectful_abstract_eval | source-shaped core helper | generic effect wrapper |
| core.py::Trace | future core/interpreter seam | trace dispatch and validity |
| core.py::Tracer, trace_ctx, typeof | future providers | canonicalization and escape checks |
| core.py::Jaxpr | existing/future Jaxpr provider | default is_high parameter scan |
| extend/core/__init__.py | future Rust re-export | same public Primitive handle |

Direct primitive construction and registration callers include ad_util,
ad_checkpoint, buffer_callback, callback, checkify, compute_on,
custom_batching, custom_derivatives, custom_partitioning, debugging, dispatch,
export, ffi, hijax, lax/*, pallas/*, pjit, random/*, shard_map, state/*,
thunky, tpu_custom_call, xla_metadata, and sparse/experimental modules.
Fixtures include api_test.py, jaxpr_effects_test.py, ffi_test.py, hijax_test.py,
key_reuse_test.py, lax_control_flow_test.py, and Pallas, shard-map,
mutable-array, roofline, export, and multiprocess suites. These callers remain
active until their own array/tracing/lowering dependencies exist.

## Object identity and defaults

Primitive(name) creates one object whose identity is independent of name and
callbacks. Python uses object identity equality and hashing; changing a
callback never changes a rule-table key. Rust aliases must preserve this:
cloning a public handle aliases one primitive, while two constructions with the
same name are different. The existing PrimitiveRef pointer identity is the
correct precedent. Do not derive equality from name or callback values.

The constructor has no optional arguments beyond name. Defaults are:

| Field | Default | Meaning |
| --- | --- | --- |
| name | constructor argument | repr/display is exactly the name |
| multiple_results | false | one result unless the consumer opts into sequence results |
| call_primitive | false | call primitive processed in final style |
| ref_primitive | false | reference primitive |
| skip_canonicalization | false | skip shaped-array mesh canonicalization branch |
| ref_allocating | false | primitive allocates references |
| is_effectful | None | compatibility field; bind does not consult it here |

Flags are per-primitive metadata: aliases observe an update. Setters or a
provider-backed field are acceptable, but copying a primitive or creating a
second identity is not.

## Callback replacement and registration returns

Five source methods replace behavior on this primitive and return the original
callable, never the primitive, execution result, or registration token:

    def_impl(impl) -> impl
    def_abstract_eval(abstract_eval) -> abstract_eval
    def_effectful_abstract_eval(rule) -> rule
    def_effectful_abstract_eval2(rule) -> rule
    def_bind_with_trace(bind_with_trace) -> bind_with_trace

Replacement is immediate and last-registration-wins. Registration does not
change name, flags, identity, or effect identity. The callback remains usable
by its caller after registration, which is required by the source form:

    @p.def_impl
    def implementation(...): ...

The first Rust form should be an ordinary method call retaining the callback
value. A helper returning () or an intermediate execution value is incorrect.

Required operation contracts:

| Stored operation | Invocation | Missing behavior |
| --- | --- | --- |
| implementation | runtime values plus ordered keyword params | NotImplementedError and exact evaluation message |
| abstract evaluation | input avals plus ordered keyword params | NotImplementedError and exact abstract message |
| effectful abstract evaluation | same shape; callback supplies avals and effects | direct callback result |
| generic effectful abstract evaluation | same user rule; wrapper adds GenericEffect(self) | generic wrapper |
| bind-with-trace | trace, args, avals, ordered params | base bind_with_trace |

The callback ABI, array/value erasure, and ownership of closures are not
defined by Python. Do not invent Box<dyn Fn(CoreIrValue)>, serde values, or
host-array conversion. Use the provider types once their Rust API is agreed.

## Exact default failures

The default messages are:

    Evaluation rule for 'foo' not implemented
    Abstract evaluation for 'foo' not implemented
    Primitive 'foo' has is_high=True but no to_lojax lowering rule.

Each is source NotImplementedError and must retain
SourceErrorClass::NotImplementedError (or the project equivalent typed error).
Do not reuse CoreIrError::NotImplemented display "must override": it loses the
primitive name and source diagnostic.

to_lojax is not registered by a def_* method. Its failure is reached only after
true is_high and a trace requiring low-level values. The default is_high scans
parameter values for a high Jaxpr and ignores input avals. Subclass/provider
overrides of is_high, to_lojax, and get_bind_params are a separate extension
seam; they must not be faked as callback registration.

## Ordered keyword parameters

Python **params preserves insertion order. This is observable to callbacks,
custom get_bind_params implementations, diagnostics, and parameter transforms.
The Rust boundary therefore requires an ordered keyword sequence (name/value
pairs or an order-preserving map); BTreeMap is not equivalent for callback
parameters. The integrated `JaxprParams` uses shared insertion-ordered `IndexMap`
storage; pass through that handle rather than sorting or copying its entries.

Required order/evaluation behavior:

1. Positional arguments are canonicalized in increasing index order.
2. Each keyword expression is evaluated once, in caller order, before dispatch.
3. bind_with_trace receives the same ordered parameters; a source override may
   transform them through get_bind_params.
4. Trace restoration runs on success and every error.

Do not sort keyword names, iterate a hash map, or stringify values lossily.

## Abstract-evaluation wrappers and GenericEffect

def_abstract_eval stores a wrapper equivalent to:

    def abstract_eval_(*args, **kwargs):
      return rule(*args, **kwargs), no_effects

It calls the user rule once, preserves its output, and attaches canonical
effects.no_effects. It does not run the implementation callback.

def_effectful_abstract_eval stores the rule directly; its return already
contains output avals and effects.

def_effectful_abstract_eval2 stores a wrapper equivalent to:

    def abstract_eval_(*args, **kwargs):
      return rule(*args, **kwargs), {GenericEffect(prim)}

Every call attaches one GenericEffect for this exact primitive. GenericEffect
is frozen, has one field prim, and compares/hashes by primitive identity, not
name or callback. Its type is registered in lowerable_effects,
control_flow_allowed_effects, and custom_derivatives_allowed_effects. Reuse
the existing EffectValue, Effects, and EffectTypeSet; do not create another
effect set.

Python performs those registrations at module initialization. Rust has no
requirement for a process-wide Primitive registry. The safe minimum is an
explicit idempotent hook, or a private once guard reached by the generic
wrapper, adding GenericEffect to the existing three sets before membership is
observed. Do not use inventory, linker discovery, a global primitive list, or
static closure initialization to simulate imports. Public/private visibility
and the exact initialization point are implementation decisions, not source
questions.

## bind and trace dispatch

Primitive.bind is a dispatch protocol, not an eager evaluator. Preserve this
order once providers exist:

    for (index, arg) in positional_args:
      c_arg = dtypes.canonicalize_value(arg)
      aval = typeof(c_arg)
      if canonicalization enabled and aval is a shaped array with non-empty
         mesh, apply source mesh compatibility/resharding branch
      if c_arg is an invalid tracer:
        raise escaped_tracer_error(c_arg)
      append c_arg and aval

    prev_trace = trace_ctx.trace
    trace_ctx.set_trace(None)
    try:
      return primitive.bind_with_trace(prev_trace, canonical_args, avals, params)
    finally:
      trace_ctx.set_trace(prev_trace)

The current bind_with_trace branch is:

    if primitive.is_high(*avals, **params) and trace.requires_low:
      with set_current_trace(trace):
        return primitive.to_lojax(*args, **params)
    return trace.process_primitive(primitive, args, params)

A Rust worker may implement this only behind explicit canonicalization,
tracer, trace-context, and aval providers. It must not substitute Vec<f32>,
host arrays, a null trace, or a direct impl call. bind invokes the current trace
path even when an implementation callback exists; impl belongs to the
evaluation trace/provider.

The minimal Trace dependency is:

    stage_value(value) -> provider result (default must fail)
    process_primitive(primitive, tracers, params) -> provider result
    invalidate()
    is_valid() -> bool
    requires_low: bool

Custom-JVP/custom-VJP processing, full_raise, and main remain future trace work.
Their absence must be a typed provider/not-implemented error, not a fake trace.

## Decorator and macro mapping

The canonical decorator map has no verified Rust macro for
@p.def_impl, @p.def_abstract_eval, @p.def_effectful_abstract_eval,
@p.def_effectful_abstract_eval2, or @p.def_bind_with_trace. These are
receiver-bound registration methods, not top-level JAX transformation
decorators such as jax.jit or jax.grad.

For the first implementation use ordinary Rust method calls and preserve the
callback value. Do not claim an attribute macro or add a receiver-independent
static registration macro. A future bang helper could be a thin forward only
after receiver/callback syntax, evaluation order, and diagnostics are defined.
An attribute macro would need a way to name and initialize a runtime
Primitive, so that is a genuine public API/initialization decision, not a
source requirement. Any such macro must share the method core and must not
execute at compile time or make a global registry.

This follows the project macro architecture: function, bang, and attribute
forms share one runtime core, while expansion does not move tracing or backend
execution to compile time. A planned macro name is not support evidence.

## Required checks

Focused tests should use observable callbacks/providers and assert:

- same-name fresh primitives are not identical; clones are identical;
- all defaults and exact repr/display are present;
- every def_* replacement is last-wins and returns the exact callback identity;
- replacement does not change primitive identity or flags;
- missing impl, abstract eval, and high-to-low lowering preserve typed class and
  exact message;
- def_abstract_eval calls once and adds no effects;
- effectful abstract eval forwards effects unchanged;
- generic effectful eval calls once, adds one identity-keyed GenericEffect, and
  registers its type in the three existing sets;
- callback keyword order is insertion order;
- provider failure occurs before later positional arguments are touched;
- trace context is restored after success and callback failure;
- requires_low plus high parameters uses to_lojax, otherwise process_primitive;
- no test passes merely because a primitive returns an input/eager host value.

## Dependency signatures and ownership handoff

The next implementation worker owns the Primitive slice in src/_src/core.rs,
plus a focused Rust test file only if root authorizes it. Behavioral signatures:

    Primitive(name)
    Primitive::bind(positional args, ordered keyword params)
    Primitive::bind_with_trace(trace, args, avals, ordered params)
    Primitive::def_impl(callback) -> same callback
    Primitive::def_abstract_eval(callback) -> same callback
    Primitive::def_effectful_abstract_eval(callback) -> same callback
    Primitive::def_effectful_abstract_eval2(callback) -> same callback
    Primitive::def_bind_with_trace(callback) -> same callback
    Primitive::impl(args, params) -> provider result / typed error
    Primitive::abstract_eval(avals, params) -> aval/effects provider result
    Primitive::get_bind_params(params) -> ordered params
    Primitive::to_lojax(args, params) -> provider result / typed error
    Primitive::is_high(avals, params) -> bool
    Trace::stage_value(value) -> provider result
    Trace::process_primitive(primitive, args, params) -> provider result
    Trace::invalidate(); Trace::is_valid() -> bool
    _effect_free_abstract_eval(rule, args, params) -> (rule result, no_effects)
    _generic_effectful_abstract_eval(rule, primitive, args, params)
      -> (rule result, GenericEffect(primitive))

These are behavioral signatures, not permission to erase all values to
CoreIrValue. Reuse PrimitiveRef identity conventions, SourceError/
SourceErrorClass, and existing effects types where providers fit. The eventual
jax::extend::core::Primitive export must re-export the same handle type; a
duplicate public Primitive splits rule-table identity.

## Open Rust decisions

Python cannot settle:

1. Typed callback ABI and closure ownership (Fn/FnMut/provider trait), because
   arrays, avals, params, and effects do not yet have one stable Rust API.
2. Representation of subclass/instance overrides for bind_with_trace, is_high,
   to_lojax, and get_bind_params. It must support observed
   CustomJVPCallPrimitive, CustomVJPCallPrimitive, and Pallas overrides.
3. Visibility and initialization point for idempotent GenericEffect
   registration.
4. The source-shaped spelling and supported receiver positions for required
   function-like and decorator attribute forms. R-10/R-11 make those forms
   mandatory where applicable; their syntax and initialization mechanism need
   a concrete Rust design, rather than an optional convenience decision.

Resolve these through established provider boundaries. They are not reasons to
invent an eager array, Python bridge, global primitive registry, or compile-time
execution. No user choice is needed for source-defined defaults, errors,
identity, callback replacement, ordering, or effect semantics.

## Remaining full scope

Primitive translation remains active beyond this slice. The unresolved
frontier includes Tracer/Trace implementations, abstract values and typeof,
canonicalization and mesh/sharding, eval_jaxpr, partial evaluation,
AD/batching/checkify/MLIR interpreter rules, callback/native ownership, and
all direct primitive callers listed above. The core file and callers must not
be marked complete from this contract alone.

