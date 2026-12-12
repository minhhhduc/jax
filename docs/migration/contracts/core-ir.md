# Core IR contract (JAX 0.12.1)

Status: source-verified research handoff. This document does not claim a Rust
IR implementation or graph completion. All upstream nodes listed below remain
`active`.

Baseline: JAX 0.12.1, commit
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`, reference checkout `jax/`.

## Evidence and graph binding

The pinned source was read directly and cross-checked with the project-local
helpers, not with a default connected store.

* Upstream GitNexus alias `jax`: indexed 2026-12-10 at the pinned commit,
  1,816 files, 65,337 nodes, and 170,934 edges; FTS is unavailable. The
  `Jaxpr` context reports exact incoming callers and the fields/methods below.
* Project-local depgraph
  `jax-v0-12-1-full-reference-20261211`: source
  `D:/work/projects/rust-jax`, revision
  `1b023c38462339b73882e2563159e44a09e4212176c07bad04a3925a7fbb9e00`,
  285,534 nodes and 355,147 edges, all active. Relevant source nodes:

  | symbol | node ID | source lines |
  | --- | --- | --- |
  | `Jaxpr` | `class:jax/jax/_src/core.py#Jaxpr` | 99–299 |
  | `JaxprEqnContext` | `class:jax/jax/_src/core.py#JaxprEqnContext` | 374–404 |
  | `JaxprEqn` | `class:jax/jax/_src/core.py#JaxprEqn` | 411–461 |
  | `new_jaxpr_eqn` | `function:jax/jax/_src/core.py#new_jaxpr_eqn` | 465–473 |
  | `Var` | `class:jax/jax/_src/core.py#Var` | 490–504 |
  | `DropVar` | `class:jax/jax/_src/core.py#DropVar` | 513–519 |
  | `Literal` | `class:jax/jax/_src/core.py#Literal` | 522–559 |
  | `AbstractValue` | `class:jax/jax/_src/core.py#AbstractValue` | 1781–1859 |
  | `DebugInfo` | `class:jax/jax/_src/linear_util.py#DebugInfo` | 284–394 |

  The depgraph edge query for `new_jaxpr_eqn` shows callers in partial
  evaluation, remat/DCE, pjit, shard_map, custom derivatives, compute_on, and
  XLA metadata, plus outgoing dependencies on `JaxprEqn`, `Var`, `Literal`,
  `current_jaxpr_eqn_context`, `resolve_input_effects`, and
  `source_info_util.new_source_info`. The `Jaxpr` edge query shows the direct
  `JaxprEqn`/`Var` ownership and callers including `make_jaxpr`, partial eval,
  AD/checkify, pjit, jaxpr utilities, and control-flow code.
* Rust GitNexus alias `rust-jax` is a separate index at
  `.gitnexus/rust-jax`; its latest recorded index was 2026-12-12 07:38 UTC
  (243 files, 5,396 nodes, 8,991 edges, staleness `unknown`). It contains the
  existing dimension, dtype, and effects providers but no corresponding IR
  symbols. A concurrent Rust refresh is owned by root; this worker did not
  refresh or mutate it.

## The source data model

### `Jaxpr`

The pinned class has exactly these slots:

```text
_all_invars: list[Var]
_outvars: list[Atom]          # Atom = Var | Literal
_eqns: list[JaxprEqn]
_effects: Effects
_debug_info: DebugInfo
_is_high: bool
_consts: list[Any]
```

There is no independent current-release `ClosedJaxpr` layout. The constructor
is `Jaxpr(constvars, invars=None, outvars=None, eqns=None, effects=no_effects,
debug_info=None, is_high=False, consts=None)` and has two source-defined paths.

1. **Normal path.** `invars`, `outvars`, and `eqns` must be non-`None`.
   `consts` is copied to a new list (or becomes `[]`); it must be empty or
   have exactly `len(constvars)` entries. `_all_invars` is a new concatenation
   `[...constvars, ...invars]`; `_outvars` and `_eqns` are new lists. Effects,
   `is_high`, and the resolved debug object are attached. Missing debug info
   uses `linear_util._missing_debug_info("core.Jaxpr")` and emits its
   deprecation warning. `DebugInfo.resolve_result_paths()` runs before any
   argument/result-count checks. If `constvars` are supplied without attached
   values, debug argument names are shifted right by `len(constvars)` because
   those leading binders are exposed as ordinary inputs.
2. **Legacy closed-Jaxpr compatibility path.** If the first argument is a
   `Jaxpr`, `outvars`, `eqns`, and `debug_info` must all be absent. Constants
   come from the second positional argument (`invars`) unless `consts=` is
   provided, in which case `invars` must be absent. `consts` must be non-`None`
   and no longer than `_all_invars`. The new object shares the original
   `_all_invars`, `_outvars`, `_eqns`, `_effects`, and `_is_high`; it copies
   `consts` and shifts debug argument names by
   `old_num_consts - new_num_consts`. This path is compatibility behavior,
   not permission to design a second closed representation.

Properties are views, not copies: `all_invars`, `outvars`, `eqns`, `effects`,
`debug_info`, `is_high`, `consts`, `num_consts`, `invars`, `constvars`,
`in_avals`, and `out_avals`. `constvars` are the first `len(consts)` all-invars;
without attached constants, all leading binders are ordinary `invars`.
`jaxpr` returns `self` as a legacy accessor and `literals` aliases `consts`.

`with_consts(consts)` constructs via `__new__`, shares every structure field,
copies the new constants, and applies the same debug-name shift. `map_jaxpr(f)`
maps the structure and returns the legacy `Jaxpr(mapped, old_consts)` form.
`replace(**kwargs)` accepts the listed fields only and raises `ValueError` for
unknown names. Its legacy `jaxpr=..., consts=...` branch returns the shared
legacy form. Replacing `invars` or `outvars` defaults debug info to
`with_unknown_names()`. Replacing `constvars` defaults attached constants to
`()`, unless `consts=` is explicitly supplied. These details are required for
sharing/identity tests; a Rust `clone` of every nested field is incorrect.

The class has no value `__eq__` or `__hash__`; instances therefore use object
identity. Its lists and dictionaries are intentionally mutable in the source
(some tests mutate a Jaxpr to test `check_jaxpr`). A Rust implementation must
make mutation explicit and scoped, while preserving identity for cache keys and
sharing structure in `with_consts`/legacy construction.

### `JaxprEqn` and construction

`JaxprEqn` has slots, in order:

```text
invars: list[Atom]
outvars: list[Var]             # Var includes DropVar at source level
primitive: Primitive
params: dict[str, Any]
effects: Effects
source_info: source_info_util.SourceInfo
ctx: JaxprEqnContext
```

The constructor stores these objects directly; it does not validate or clone
them and has identity equality. `replace(invars=None, outvars=None,
primitive=None, params=None, effects=None, source_info=None, ctx=None)`
shares every field not explicitly replaced and returns a new equation.
`source_info.name_stack` is relative to the enclosing Jaxpr, not the caller.

`new_jaxpr_eqn(invars, outvars, primitive, params, effects, source_info=None,
ctx=None)` is the checked factory. Its order is observable:

1. Default `source_info` with `source_info_util.new_source_info()`.
2. Default `ctx` with `current_jaxpr_eqn_context()`.
3. Resolve indexed `JaxprInputEffect` values using `invars`. Literal inputs
   cause that input effect to be dropped; variable inputs replace the integer
   position with the actual variable. Non-indexed effects pass through.
4. Only when `config.enable_checks` is enabled, assert every input is `Var` or
   `Literal` and every output is `Var`.
5. Construct `JaxprEqn`.

Do not move validation ahead of effect resolution or silently normalize effect
sets. Existing Rust `effects::Effects`, `JaxprInputEffect`, and their source
identity/value policies are the dependency to reuse.

### `Var`, `DropVar`, and identity

`Var` has only one slot, `aval`, and its constructor asserts that the value is
an `AbstractValue`. There is no hidden counter or name field in this release;
`repr` uses the allocation id and `aval.str_short()`. Every `Var(aval)` is a
fresh identity. `DropVar(aval)` calls the same constructor, prints `_`, and is
used when an equation result is dead. It is treated as a `Var` for syntax and
typing but is deliberately not inserted into the environment by Jaxpr checking
or evaluation. The Rust identity adapter must therefore preserve both
allocation identity and the `DropVar` predicate; an integer gensym counter is
not source-equivalent.

### `Literal`

`Literal` is final and has only `val` and `aval`; construction stores both
without conversion. It has no value equality or normal hash (`__hash__ = None`).
Its separate `.hash` property is best-effort:

* return `hash(val)` for hashable values;
* for a configured literalable type, attempt `hash((val.item(), val.dtype))`;
* return `None` on `TypeError`, missing `.item`/`.dtype`, or invalid value.

Literal values can be arbitrary-precision Python integers and must not be
forced through an `i32`/`i64` path. Non-scalar array-like values are generally
hoisted into `constvars`, not represented as literals; `is_literalable` accepts
registered scalar types or values for which `np.ndim(x) == 0`.

The external import is **NumPy** (`import numpy as np`), not JAX's
`jax.numpy` (`jnp`). In the core source, NumPy-dependent literal operations
are `np.shape(self.val)`, `np.asarray(self.val).item()` for scalar pretty
printing, `np.ndim` in literalability/hoisting, and registered `np.ndarray`/
`np.generic` checks elsewhere in abstractification. JAX `jnp` appears only in
examples/docstrings in this region. External NumPy is intentionally not a Rust
port dependency; this contract does not select a replacement crate, native
array ABI, or eager conversion. The Rust implementation is standalone
and does not port external NumPy; Rust-native host scalar/array providers may
cover the equivalent IR values, while exact unresolved JAX host operations
remain individually escalatable. This does not reduce the required full
translation of the in-scope `jax.numpy` namespace.

### External-NumPy operation inventory

This is the bounded `jax/jax/_src/core.py` inventory; it must not be confused
with the separate `jax.numpy` translation. Every `np` below is from the
external `numpy` import at the top of `core.py`:

| source | operation | role |
| --- | --- | --- |
| 549–550 | `np.shape(val)`, `np.asarray(val).item()` | scalar/array literal pretty-printing |
| 568 | `np.ndarray` in the comment only | documents scalar fast path; no call |
| 574 | `np.ndim(x)` | `is_literalable` scalar acceptance |
| 579 | `np.ndim(val)` and `nbytes` | `is_hoistable` non-scalar/size test |
| 884 | `np.integer` | `check_integer_conversion` dtype predicate |
| 1940 | `np.shape(x)` | generic `abstractify` shape extraction |
| 2060–2063 | `np.dtype` | `_dtype_object` conversion unless an extended dtype |
| 2694 | `np.inexact` | primal-to-tangent dtype category test |
| 2801 | `np.inexact` | auto-pcast dtype category test |
| 3104 | `np.dtype(np.bool_)` | empty abstract token shape/dtype |
| 3309 | `np.int32`, `np.int64` | dimension-as-value fast-path type checks |
| 3421–3425 | `np.int32`, `np.int64` | concrete dimension result conversion |
| 3959 | `np.dtype` | dtype normalization in type checking |

`jnp` occurs at core.py 1710–1740 only inside examples/docstrings (`jnp.sin`,
`jnp.sum`, etc.), and at 1985 in an error-message suggestion. Those are not
external-NumPy implementation dependencies. Other external-NumPy uses in
`abstract_arrays.py`, `avals.py`, and `array.py` are separate dependency
frontiers and must be inventoried by their respective owners; they are not
silently covered by this core IR contract.

### `AbstractValue`

The base class is an abstract protocol, not an array implementation. The
exact first-consumer methods are:

```text
is_high() -> bool                         # default false
to_tangent_aval() -> AbstractValue        # required override
to_ct_aval() -> AbstractValue             # required override
at_least_vspace() -> AbstractValue        # alias to tangent
update_weak_type(weak_type) -> AbstractValue   # default self
update_manual_axis_type(mat) -> AbstractValue  # default self
strip_weak_type() -> AbstractValue         # update_weak_type(false)
normalize() -> AbstractValue              # strip_weak_type
update(**kwargs) -> AbstractValue         # required override
lo_ty() -> list[AbstractValue]            # [self]
lower_val(val) -> list[Any]                # [val]
raise_val(*vals) -> Any                    # exactly one value
str_short(short_dtypes=false, mesh_axis_types=false) -> str
dec_rank(size, spec) -> AbstractValue
inc_rank(size, spec) -> AbstractValue
leading_axis_spec() -> Any                # default 0
shard(mesh, manual_axes, check_vma, spec) -> AbstractValue
unshard(mesh, check_vma, spec) -> AbstractValue
reshard(sharding) -> AbstractValue
vspace_add(x, y) -> Any
raise_val2(lo_vals_ft) -> Any
lower_val2(hi_val) -> Any
```

The rank/sharding methods delegate to core aval providers (`mapped_aval`,
`unmapped_aval`, `shard_aval`, `unshard_aval`, `reshard_aval`) and are not
permission to implement eager numerical behavior. Existing Rust
`ShapeDim`/dimension protocols, `DType`/`ExtendedDType`, and effects metadata
must be reused. Do not introduce a competing shape or dtype value hierarchy.
`ShapedArray` is a later provider: source construction canonicalizes shape and
dtype, tracks weak type, sharding, manual-axis type, memory space, layout, and
uses the native weak-value interner for identity sharing.

## Context, debug, effects, and native boundary

`JaxprEqnContext` is `@immutable` and interned by the native
`weak_value_interner`. It stores `xla_metadata` (a copied dictionary or
`None`) and a tuple of config values from `config.jaxpr_eqn_ctx_vals()`. It has
no custom equality or hash: interned identity is the cache key. Its manager
swaps XLA metadata and thread-local config values on entry and restores both on
exit. The Rust contract needs an explicit provider for config snapshots and
metadata scope; it must not use a process-global mutable singleton.

`DebugInfo` is the `linear_util` named tuple
`(traced_for, func_src_info, arg_names, result_paths)`. Result paths may start
as a thunk or `initial_result_paths` and are resolved before a Jaxpr stores the
object. `assert_arg_names(n)` allows `None` or exact length; result paths allow
`None` or exact tuple length. `with_unknown_names()` clears both. Jaxpr's
const/invar boundary shifts `arg_names`, and replacing input/output binders
clears them. A Rust debug adapter may represent a resolved-only subset first,
but it must preserve these validation/shift points before enabling checks.

Effects are not strings. Reuse `src/_src/effects.rs`: `Effects` is a
heterogeneous collection with source-aware identity/value comparison,
`JaxprInputEffect<I>` preserves its concrete class on `replace`, and the
existing `ShapeDtype`/`ShapeDim` metadata is the source of effect ordering.
`new_jaxpr_eqn` must call the existing input-effect resolver rather than
duplicating it.

The JAX weak-value interner is implemented in `jax/jaxlib/weak_value_interner.h`
and `.cc` using Python objects, nanobind, weak references, sharded locks, and
reentrant hash maps. It is a native CPython-facing algorithm. Requirements
R-02/R-06 mean the Rust port must preserve that native component and expose a
separate Rust-facing identity/interning adapter when a Python-free ABI exists;
it must not rewrite the C++ interner or pretend the existing nanobind entry
point is a Rust runtime path.

## Bounded implementation slices

These are ordered by actual dependencies, not by file naming. They are
implementation assignments, not graph deactivation claims.

### Slice A — IR identity/value shells

Owner: core IR translator; target `src/_src/core.rs` and a focused
`tests/core_ir_test.rs` fixture (crate wiring remains root-owned).

Implement only the data model and source-defined constructors:

* `AbstractValue` as an object-safe provider trait exposing the exact methods
  above, with explicit `CoreIrError::UnsupportedProvider` for unresolved
  operations; connect concrete shape/dtype methods through existing providers.
* identity-preserving `Var`, `DropVar`, `Literal`, `Atom`, and `JaxprEqn` shells.
  Identity must be pointer/allocation-based; `Var` must not acquire a counter.
  The `DropVar` predicate must survive use as an equation output.
* `PrimitiveRef` as an opaque identity-bearing primitive handle with a name and
  callback/provider boundary; no eager interpreter or numerical fallback.
* `DebugInfo`/`SourceInfo` bounded adapters sufficient for constructor checks,
  preserving name shifts and unknown-name invalidation.
* `JaxprEqnContext` snapshot identity and a provider trait for config/XLA
  metadata; do not emulate the CPython interner internally until its ABI is
  decided.

Required checks: two fresh Vars are unequal, cloned handles preserve identity,
DropVar is excluded from an environment write, Literal retains arbitrary
precision integer values and has no equality, equation `replace` shares
unchanged fields, and context snapshots restore provider state after a scoped
manager.

### Slice B — Jaxpr constructor and sharing contract

Owner: core IR translator; same Rust target after Slice A.

Implement the normal and legacy constructor paths, properties, `with_consts`,
`map_jaxpr`, and `replace` exactly as described above. Tests must assert list
pointer sharing for the legacy constructor and `with_consts`, copied constants,
const/invar splitting, old-minus-new debug-name shifts, unknown-name invalidation,
and the exact assertion/`ValueError` boundaries. Do not add a separate
`ClosedJaxpr` type or change the upstream path.

### Slice C — equation factory and effect boundary

Owner: core IR translator with effects owner as dependency; same target.

Implement `new_jaxpr_eqn` and `resolve_input_effects` using existing
`effects::Effects`/`JaxprInputEffect`. Test indexed effects against variable
and literal inputs, preserving drop/replace behavior and validating atoms only
after resolution when checks are enabled. Add source/context defaulting tests
and ensure explicit context/source objects are not cloned.

### Slice D — first consumer, partial evaluation handoff

Owner: later partial-evaluation translator; source
`jax/jax/_src/interpreters/partial_eval.py` mapped to
`src/_src/interpreters/partial_eval.rs`. Depends on A–C plus tracing and
array providers. The first bounded entry is `tracers_to_jaxpr`, which creates
Vars via `gensym`, emits equations through `new_jaxpr_eqn`, computes effects,
constructs Jaxpr, and optionally checks it. Keep DCE/AD/batching/lowering
frontiers active until their own providers exist.

## Active frontiers and escalation

The following are intentionally unresolved and must not be hidden by a stub:

* External NumPy behavior in `Literal.pretty_print`, `is_literalable`,
  `is_hoistable`, abstractification, dtype predicates, and scalar conversion
  is not ported as an external dependency. Equivalent Rust-native IR values
  may be supported; any individual unresolved JAX host operation still needs
  source evidence and escalation. This is distinct from the required complete
  translation of the in-scope `jax.numpy` API.
* A Python-free Rust ABI for the C++ weak-value interner and for array-backed
  literal values. The existing nanobind/CPython boundary is evidence of a
  native dependency, not a usable Rust interface.
* Full `Primitive` callback/abstract-eval representation, tracing/Tracer
  identity, array storage, sharding, and evaluator/lowering behavior.
* `DebugInfo` traceback/source-frame provider and the complete config/XLA
  metadata scope implementation.
* Public exports, macro forwards, depgraph state changes, and Rust index
  refresh; all remain root-owned.

No graph status was changed. The source nodes and all dependent callers remain
active until the corresponding Rust implementation and focused behavior tests
are reviewed.
