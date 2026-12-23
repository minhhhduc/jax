# Core Jaxpr construction and sharing proposal

Status: proposal only. No production code is changed by this slice. The
proposal is based on the pinned JAX 0.12.1 source at commit
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`, especially
`jax/_src/core.py:99-303`, `:411-473`, and `:522-559`.

This slice implements the normal and legacy `Jaxpr` constructor paths,
properties, `with_consts`, `map_jaxpr`, and `replace`. It does not implement a
pretty-printer, evaluator, native context interner, primitive callback VM,
`SourceInfo`, or unresolved NumPy host operations.

## Proposed ownership model

The source has mutable lists whose identity is observable. Rust should make
that mutability explicit while sharing the list allocation:

```text
SharedList<T> = Arc<RwLock<Vec<T>>>
SharedEffects = Arc<Effects>
SharedDebugInfo = Arc<linear_util::DebugInfo>
```

`Jaxpr` is a handle around an `Arc<JaxprInner>`. `JaxprInner` contains
`all_invars: SharedList<Var>`, `outvars: SharedList<Atom>`,
`eqns: SharedList<JaxprEqn>`, `effects: SharedEffects`,
`debug_info: SharedDebugInfo`, `is_high: bool`, and
`consts: SharedList<CoreIrValue>`. A normal constructor allocates fresh
structure lists. Legacy construction and `with_consts` create a new Jaxpr
handle while sharing every structure allocation and copying only the const
values list. This models the source's object identity plus list aliasing
without introducing a separate `ClosedJaxpr` layout.

Properties return shared-list handles for direct source lists rather than
copying structure. `constvars` always returns a new shallow list of the first
`consts.len()` variable handles. `invars` returns a new shallow suffix list
when consts are attached, but aliases `all_invars` exactly when there are no
attached consts. Thus mutating a sliced property does not mutate
`all_invars`, while zero-const `invars` does. `in_avals` and `out_avals` are
newly collected aval handles, as in the source property comprehensions.
`jaxpr` returns the same Jaxpr handle; `literals` aliases `consts`.

Mutation is only through explicit `SharedList` write access; no implicit deep
clone is permitted.

## Proposed constructor signatures

Rust cannot overload Python's positional/keyword constructor, so the source
paths are named explicitly:

```rust
impl Jaxpr {
    pub fn new_normal(
        runtime: &dyn JaxprConstructionRuntime,
        constvars: Vec<Var>,
        invars: Vec<Var>,
        outvars: Vec<Atom>,
        eqns: Vec<JaxprEqn>,
        effects: Effects,
        debug_info: Option<DebugInfo>,
        is_high: bool,
        consts: Option<Vec<CoreIrValue>>,
    ) -> Result<Self, JaxprError>;

    pub fn from_legacy(
        jaxpr: &Jaxpr,
        consts: Vec<CoreIrValue>,
    ) -> Result<Self, JaxprError>;
}
```

`new_normal` copies `consts` into a fresh list (or uses an empty list), checks
that attached consts are empty or pair one-for-one with `constvars`, creates a
new concatenated `all_invars`, and copies `outvars`/`eqns` into fresh lists.
It resolves debug result paths before argument/result checks. Missing debug
metadata uses `linear_util::_missing_debug_info("core.Jaxpr")`, preserving its
warning/error boundary. When constvars have no attached values, it shifts
debug argument names by the number of leading constvars.

`from_legacy` is the explicit Rust equivalent of `Jaxpr(jaxpr, consts)`.
It asserts/reports the source constraints that the old structure is the only
argument source and that `consts.len() <= all_invars.len()`, shares all
structure/effect/highness handles, copies const values, and shifts names by
`old_num_consts - new_num_consts`. It does not create a `ClosedJaxpr` type.

## Method behavior matrix

| Source operation | Rust proposal | Source default/error | Provider/delegated boundary test |
| --- | --- | --- | --- |
| `Jaxpr.__init__` normal | `new_normal` | required lists; const pairing assertion; resolve debug before checks | debug thunk order, shifts, count failures |
| `Jaxpr(jaxpr, consts)` | `from_legacy` | forbidden extra constructor fields; bounded const count | structure/effect/list identity and copied consts |
| properties | shared direct lists plus shallow const/invar lists | const/invar split by attached-const count | pointer sharing and sliced-container mutation |
| `with_consts` | `with_consts` | copied values, shared structure, old-minus-new shift | sharing and shift regression |
| `map_jaxpr` | `map_jaxpr(F)` | legacy return path, const values copied | callback once and legacy sharing |
| `replace(**kwargs)` | typed `replace` / `replace_named` | unknown names are `ValueError`; input/output changes clear names | unchanged field identity, name invalidation |
| `DebugInfo.resolve_result_paths` | existing linear-util method | thunk/provider errors propagate with class/cause | thunk runs before count validation |
| `JaxprEqn` storage/replace | opaque storage-only constructor | no primitive evaluation or default fake context | replacement shares untouched fields |
| Literal construction | raw `val` + `AbstractValueRef` | no NumPy conversion or eager hash | arbitrary raw value retained; NumPy operations stay active |
| pretty-print/evaluation/context | explicit provider traits | unsupported until real providers exist | failure is explicit, never fake success |

The constructor result uses a small `JaxprError` adapter for source assertion,
debug-resolution, deprecation, and debug-count failures. The adapter must
retain a source error class/cause where an existing project error provides
one; it must not silently turn a provider failure into an empty successful
Jaxpr.

## Debug-name shift helper

The exact source helper is:

```text
shift_arg_names(debug_info, delta):
  delta == 0 or arg_names is None -> same DebugInfo
  delta > 0 -> prepend delta empty names
  delta < 0 -> retain arg_names[-delta:]
```

The Rust helper should use `DebugInfo::arg_names()` and
`DebugInfo::replace(DebugInfoReplacement { ... })`; it must not duplicate
DebugInfo storage or mutate the shared metadata. Result-path thunks are
resolved before this helper is used by normal construction. Unknown-name
replacement uses the existing `DebugInfo::with_unknown_names()`.

## Sharing and replacement signatures

```rust
impl Jaxpr {
    pub fn all_invars(&self) -> SharedList<Var>;
    pub fn constvars(&self) -> JaxprVarView;
    pub fn consts(&self) -> SharedList<CoreIrValue>;
    pub fn literals(&self) -> SharedList<CoreIrValue>;
    pub fn invars(&self) -> JaxprVarView;
    pub fn outvars(&self) -> SharedList<Atom>;
    pub fn eqns(&self) -> SharedList<JaxprEqn>;
    pub fn effects(&self) -> SharedEffects;
    pub fn debug_info(&self) -> SharedDebugInfo;
    pub fn is_high(&self) -> bool;
    pub fn num_consts(&self) -> usize;
    pub fn jaxpr(&self) -> Self;
    pub fn in_avals(&self) -> Vec<AbstractValueRef>;
    pub fn out_avals(&self) -> Vec<AbstractValueRef>;

    pub fn with_consts(&self, consts: Vec<CoreIrValue>) -> Result<Self, JaxprError>;
    pub fn map_jaxpr<F>(&self, f: F) -> Result<Self, JaxprError>
    where F: FnOnce(&Jaxpr) -> Result<Jaxpr, JaxprError>;
    pub fn replace(
        &self,
        runtime: &dyn JaxprConstructionRuntime,
        replacement: JaxprReplacement,
    ) -> Result<Self, JaxprError>;
    pub fn replace_named(
        &self,
        runtime: &dyn JaxprConstructionRuntime,
        fields: BTreeMap<String, JaxprField>,
    ) -> Result<Self, JaxprError>;
}
```

`with_consts` shares all structure and effects, validates the bound, copies
the supplied const list, and shifts names by old-minus-new const count.
`map_jaxpr` maps the structure and returns the legacy shared-structure form
with the original const values copied. `replace` routes through the normal
constructor, so every structure list is fresh even for unchanged fields,
while unchanged effects and DebugInfo are shared. Its input/output name
invalidation compares list contents, not list container identity. `replace`
uses typed optional fields;
`replace_named` is the dynamic compatibility entry point that can preserve
the source `ValueError` for unknown names without introducing a generic VM.
Replacing `invars` or `outvars` defaults debug info to
`with_unknown_names()`. Replacing `constvars` defaults consts to an empty
list unless consts are supplied explicitly. Unchanged fields are shared;
changed lists are fresh.

## Minimal atom/literal/equation boundaries

The constructor stores these values and does not interpret them:

```rust
pub enum Atom { Var(Var), Literal(Literal) }

pub struct Literal {
    pub val: CoreIrValue,             // raw value, no NumPy conversion
    pub aval: AbstractValueRef,
}

pub struct PrimitiveRef { /* identity-bearing opaque primitive provider */ }
```

`Literal` has no value equality or normal hash. Its source hash/pretty
printing, literalability, and `np.asarray`/`np.shape`/`np.ndim` behavior stay
an explicit external-NumPy frontier; this proposal does not select a
replacement dependency.

`JaxprEqn` is a storage-only identity handle with shared list fields for
`invars`/`outvars`, an opaque `PrimitiveRef`, a mutable typed parameter map,
shared `Effects`, and injected opaque `SourceInfo`/`JaxprEqnContext` handles.
Its constructor stores objects directly, and `replace` shares every field not
explicitly replaced. `SourceInfo` remains owned by the future
`source_info_util.rs`; it is not recreated in `core.rs`. Context interning and
defaulting remain a provider boundary until the config/native context provider
exists.

## Required behavior tests before implementation handoff

- normal constructor creates fresh structure lists and copies const values;
- missing/attached constvar split and exact argument-name shifts;
- deferred result paths resolve before count checks;
- legacy and `with_consts` share every structure list/effect/highness handle
  but copy const values;
- properties are views and constvar/invar boundaries are correct;
- `map_jaxpr` preserves const values through the legacy path;
- replacement shares unchanged fields, clears names for input/output changes,
  clears consts for constvar changes, and rejects unknown names;
- Jaxpr identity is pointer-based and no separate ClosedJaxpr exists;
- Literal stores arbitrary raw values without NumPy conversion;
- equation replacement shares unchanged fields and never invokes a primitive;
- delegated SourceInfo/context/config/pretty-print/evaluator operations fail
  explicitly until their providers exist.

## Questions for root before implementation

1. Confirm `JaxprError` should be a new core adapter or reuse an existing
   project error family for source assertions/debug-resolution failures.
2. Confirm `SharedList<T> = Arc<RwLock<Vec<T>>>` and range-view handles as the
   explicit mutable-sharing representation, rather than a non-thread-safe
   `Rc<RefCell<_>>`.
3. Confirm that `JaxprEqn` may use opaque injected `SourceInfo` and context
   handles for its storage-only constructor while their providers remain
   active, or defer equation construction until those modules land.
4. Confirm the typed `replace` plus `replace_named` pair as the Rust mapping
   for Python keyword replacement and unknown-key diagnostics.
