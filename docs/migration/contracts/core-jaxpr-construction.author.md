# Core Jaxpr construction implementation

Status: bounded construction/sharing slice implemented and constructor
validation/replacement diagnostics fixed. Full Jaxpr tracing,
equation effect resolution, primitive evaluation, pretty printing, native
contexts, and external-NumPy literal operations remain active frontiers.

## Source mapping

Pinned source: `jax/_src/core.py` at
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`.

- `Jaxpr` lines 99-299 -> `src/_src/core.rs::Jaxpr`.
- `_shift_arg_names` lines 303-310 -> `shift_jaxpr_arg_names`.
- `JaxprEqn` lines 411-461 -> storage-only `JaxprEqn` and replacement.
- `Var`/`DropVar` identity handles are reused from the preceding core slice.
- `AbstractValue` handles are reused through `AbstractValueRef`.
- `DebugInfo` is reused from `linear_util.rs`; no duplicate debug metadata was
  added to core. SourceInfo/context remain opaque injected handles owned by
  future source-shaped modules.

## Implemented source behavior

Normal construction allocates fresh all-invar/outvar/equation/const
containers, copies shallow handles, resolves result paths before independent
check reads, performs exact const pairing, and shifts names when unattached
constvars become ordinary inputs. Legacy construction and `with_consts` share
structure/effects/highness while copying constants and shifting names.

Properties preserve the source's asymmetric shallow-container behavior:
`constvars` is always a new prefix list; attached-const `invars` is a new
suffix list; zero-const `invars` aliases `all_invars`. Normal replacement
routes through the normal constructor, freshening structure lists while
sharing unchanged effects/debug metadata. Input/output name invalidation uses
list content identity semantics. Named replacement preserves normal
constructor-before-unknown-key ordering and legacy unknown-key-before-legacy
construction ordering. Explicit normal replacement `consts=None` normalizes
to an empty constants list, while legacy `jaxpr=` replacement keeps the
source's `None`-means-current-constants behavior. Debug name/result count
checks are fallible and return a classified `AssertionError` source error
instead of unwinding, using the source NamedTuple representation in its
diagnostic. Dynamic replacement accepts ordered keyword entries and
normalizes duplicate names with mapping last-value/first-position semantics;
unknown diagnostics retain entry order and use each `JaxprField`'s
fallible source-representation boundary; opaque dynamic values require an
explicit provider and provider errors retain their class/cause. Legacy
unknown names are reported before
validating malformed `jaxpr`/`consts` values. A recognized keyword paired with
the wrong field variant is rejected as a typed source error before
unknown-key reporting. Legacy replacement retains the receiver's constants
when `jaxpr` changes and `consts` is omitted or explicitly `None`.
Opaque dynamic values use `JaxprField::with_source_repr` rather than inferred
Rust debug output. Deferred result paths use
`ResultPaths::callable_with_repr` when public assertion diagnostics need to
render the otherwise opaque callback identity. The initial-result marker uses
the real shared Rust identity address with the source module/class path as an
explicit Rust-owned adaptation of Python's default object repr; callers may
override its repr at a source boundary. The normal Jaxpr constructor resolves
callbacks before checking.

Literal handles preserve allocation identity in Atom equality and retain raw
values without NumPy conversion. Equation replacement shares unchanged
storage fields and stores primitive/source/context objects without invoking
them. Primitive evaluation, SourceInfo, context interning, and literal
pretty-print/hash providers are intentionally not faked.

## Verification

- `cargo fmt --all -- --check`
- `cargo test --test core_jaxpr_test` (15 passed)
- `cargo clippy --test core_jaxpr_test -- -D warnings`

The focused tests cover check-read count, debug shifts and result-path order,
const/invar slice-container identity, legacy/`with_consts` sharing and copied
constants, normal replacement freshening/debug sharing/content invalidation,
legacy and normal unknown-key order, map callback sharing, literal identity,
and equation replacement identity.
The regression additions cover explicit `consts=None`, non-panicking
classified count failures with exact source diagnostics, ordered/value-
preserving unknown diagnostics, malformed recognized field variants, legacy
unknown precedence, receiver-constant retention, duplicate-key mapping
semantics, shared Python key quoting, and fallible opaque-value providers.
