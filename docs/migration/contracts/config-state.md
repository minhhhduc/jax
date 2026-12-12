# Configuration state contract

Status: source-derived proposed contract; documentation only in this slice.
The Rust implementation is intentionally not part of this task. The state
algorithm is pending verification of the native config boundary and must not
replace native storage with an unconnected Rust TLS registry.

## Source authority and ownership

The source authority is the pinned JAX v0.12.1 tree at
jax/jax/_src/config.py. The canonical dependency graphs are
jax-v0-12-1-full-reference-20261211 and
jax-v0-12-1-full-working-20261211; the local GitNexus helper is an explicit
query route for jax/rust-jax. No graph/index state is changed by this contract.

| Python source | Rust target | Initial Rust tests |
| --- | --- | --- |
| jax/jax/_src/config.py:81-242 (Config) | src/_src/config.rs::Config | tests/config_test.rs |
| config.py:249-372 (State, StateContextManager) | src/_src/config.rs::State<T>, StateGuard<T> | registry, nesting, unwind, hooks |
| config.py:374-641 (bool_state, enum factories) | typed state constructors and parsers | validation and defaults |
| config.py:1739-1860 (x64/promotion states) | three initial public state definitions | x64/promotion context tests |

This is a contract for the reusable state mechanism and the first three
configuration values. It does not claim that all of config.py, core.py, or
typing.py is ported.

## Scope boundary

The first complete slice contains:

- a process-global registry with named, typed options;
- a process-global value and a per-thread stack of local overrides for each
  option;
- parser-before-mutation validation;
- nested, panic/unwind-safe scoped restoration through an RAII guard;
- global and thread-local update hooks, installed at construction and called
  with the same ordering as JAX;
- metadata identifying options that participate in JIT cache keys and trace
  context;
- jax_enable_x64, jax_explicit_x64_dtypes, and
  jax_numpy_dtype_promotion with their source defaults and parsers;
- typed reads used by later dtype/core work, without making x64 or promotion
  unconditionally false/standard when a provider has not been connected.

The following remain active staged work, not silently unsupported success:

- the remainder of config.py option catalog and its aliases;
- Abseil flag registration/parsing (config_with_absl,
  complete_absl_config, and parse_flags_with_absl);
- environment/CLI bootstrapping beyond the three initial options;
- native jax_jit.set_enable_x64_state integration;
- trace-context and jaxpr-equation-context consumers in core/tracing;
- user extension contexts, mesh/device contexts, and native config extension
  compatibility;
- public top-level re-exports and all Python decorator/macro surface.

No config implementation may add placeholder flags or make a missing provider
appear as a known default. A caller that needs dtype behavior before the
config provider is connected must pass an explicit DtypeConfig (the existing
bounded dtype contract); the future adapter must map the live state, including
x64 and promotion mode, rather than assume its defaults.

## State model

The source State inherits native config_ext.Config. Its constructor and local
state operations are native-owned: config.py:249 calls the native super
constructor, and StateContextManager calls swap_local/set_local. The pinned
jaxlib config API exposes Config::Get, GetGlobal, SetGlobal, GetLocal,
SetLocal, and SwapLocal over native objects; trace context is also native
storage. A Rust port must preserve this boundary through an injected provider,
not silently reimplement it with a disconnected std TLS store. No Python
runtime or universal dynamic object store is required. The proposed public
Rust shapes are:

    pub struct Config { /* named StateEntry values and metadata */ }

    pub struct State<T: ConfigValue> {
        /* stable id, name, shared global cell */
    }

    pub struct StateGuard<T: ConfigValue> {
        // !Send/!Sync: drop in the thread that entered it.
        _not_send: std::marker::PhantomData<std::rc::Rc<()>>,
        /* state id and TLS stack token */
    }

    pub trait ConfigValue: Clone + Send + Sync + 'static {}

    // Production storage is raw and associated-type based. See
    // config-native-boundary.md for the complete operation set. NativeSlot::Unset
    // is distinct from a valid value representing Python None; Option<T> is
    // only a typed convenience view, never the native wire value.
    pub trait NativeConfigProvider {
        type Value;
        type Id;
        type Error;
        // register/get/get_global/get_local/set_global/set_local/swap_local,
        // ordered snapshots, and exact tuple operations.
    }

    impl<T: ConfigValue> State<T> {
        pub fn name(&self) -> &str;
        pub fn value(&self) -> T;                 // local or global
        pub fn get_global(&self) -> T;
        pub fn set_global(&self, value: T) -> Result<(), ConfigError>;
        pub fn with(&self, value: T) -> Result<StateGuard<T>, ConfigError>;
        pub fn with_default(&self) -> Result<StateGuard<T>, ConfigError>;
    }

    impl Config {
        pub fn update(&self, name: &str, value: ConfigValueArg)
            -> Result<(), ConfigError>;
        pub fn read(&self, name: &str) -> Result<ConfigValueArg, ConfigError>;
        pub fn values(&self) -> ConfigSnapshot;
        pub fn jit_key_context(&self) -> ConfigSnapshot;
        pub fn trace_context(&self) -> ConfigSnapshot;
    }

The exact native provider may use the jaxlib config object or a later Rust
native equivalent; this contract does not authorize a std RwLock/TLS
replacement. A test-only provider may model per-thread stacks to verify the
wrapper, but production State delegates opaque value/global/local/swap
operations to the injected provider. Typed methods use an explicit codec. A
guard is deliberately non-Send and enters/exits in LIFO order; explicit
`finish` propagates restoration errors while `Drop` is best effort. Provider
type mismatches are internal errors, never user visible coercions.

Config owns the name-to-entry map. Registration rejects a duplicate name with
ConfigError::DuplicateOption { name }; update/read of an unknown name returns
ConfigError::UnknownOption { name }. A typed registry argument is preferable
to accepting arbitrary Box<dyn Any> at public call sites:

    pub enum ConfigValueArg {
        Bool(bool),
        ExplicitX64(ExplicitX64Mode),
        NumpyDtypePromotion(NumpyDtypePromotion),
    }

The registry may expose generic register_bool/register_enum helpers for future
options, but this first slice must register only the three source options.
Config::read returns the current thread-visible value; it does not return a
global value while a local context is active. A separate typed get_global
exists because source hooks use that distinction.

## Mutation, scope, and hook semantics

The source order is observable and must be retained:

1. Parse and validate the candidate value.
2. For global update, replace the process-global value, release its lock, then
   invoke the global hook with the new value.
3. For a local context, push the parsed value on this thread's stack, then
   invoke the thread-local hook with the new value.
4. On StateGuard drop, call the provider's set_local with the previous value
   returned by swap_local and invoke the thread-local hook with that value, or
   None when the provider reported an unset state.

Invalid input must fail before any cell, stack, or hook changes. A global update
made while this thread has a local override changes the global fallback but does
not replace the active local value. Exiting the local scope then exposes the
newly updated global value. Hook callbacks run after the state change; a
callback panic does not roll the state back, matching the source callback shape
and allowing Rust unwinding to proceed. Hooks are optional and are not
fabricated for options that have no provider.

Construction parses the default first, stores it as the global value, and
invokes a supplied global hook once with that value. An _add_hooks-equivalent
registration invokes a newly installed global hook immediately with the
current global value. This is required for the eventual jax_jit x64 adapter;
the config slice must not call that adapter before it exists.

State::with is the Rust equivalent of Python StateContextManager. Its guard's
Drop performs restoration, so normal return, early return, and panic all
restore nested scopes. The implementation must not expose a public operation
that pops an arbitrary state out of order. A closure helper is also provided
for ordinary Rust functions:

    pub fn with_state<T, R>(
        state: &State<T>, value: T, f: impl FnOnce() -> R
    ) -> Result<R, ConfigError>;

This helper enters the guard before calling f and drops it afterward. It is
the bounded replacement for StateContextManager.__call__; it is not an
attribute-procedure macro. A future #[jax::...] decorator may be added only
with shared macro infrastructure and must preserve the same guard behavior.
Function-like convenience macros, if exposed by jax::macros, must expand to
the same typed state/closure path and may not create independent state. No
macro is required to implement this contract.

## Metadata and downstream providers

Each state stores:

    pub struct StateMetadata {
        pub include_in_jit_key: bool,
        pub include_in_trace_context: bool,
        pub include_in_jaxpr_eqn_ctx: bool,
    }

jit_key_context and trace_context return deterministic name/value pairs for
states whose corresponding bit is true. Values must be read from the current
thread-visible state, and snapshots must be immutable. The first three states
set JIT and trace inclusion to true and jaxpr-equation inclusion to false,
exactly as config.py; they do not themselves implement cache keys or tracing.

The eventual global-hook provider for enable_x64 is
jax_jit.set_enable_x64_state. It must be connected through the hook interface,
not by hard-coding an always false value. Dtype canonicalization/promotion
and core tracing consume typed state snapshots when their providers are ready.
Until then, unsupported callers remain explicit rather than silently reading a
fabricated global.

## Initial option catalog

The source names, Rust identifiers, defaults, accepted values, and metadata
are fixed:

| Source state | Rust state/enum | Default | Context default | JIT/trace |
| --- | --- | --- | --- | --- |
| jax_enable_x64 / enable_x64 | State<bool> | false | true (no-argument scope) | yes/yes |
| jax_explicit_x64_dtypes / explicit_x64_dtypes | State<ExplicitX64Mode> | Warn | no implicit context value; argument required | yes/yes |
| jax_numpy_dtype_promotion / numpy_dtype_promotion | State<NumpyDtypePromotion> | Standard | no implicit context value; argument required | yes/yes |

    #[repr(u8)]
    pub enum ExplicitX64Mode { Warn, Error, Allow }

    pub enum NumpyDtypePromotion { Standard, Strict }

    pub static ENABLE_X64: State<bool>;
    pub static EXPLICIT_X64_DTYPES: State<ExplicitX64Mode>;
    pub static NUMPY_DTYPE_PROMOTION: State<NumpyDtypePromotion>;

The static spelling is a proposed Rust naming convention; the public module
should also provide source-shaped helpers (enable_x64,
explicit_x64_dtypes, and numpy_dtype_promotion) once top-level exports are
wired. A helper with no argument is valid only for enable_x64; the other two
must reject omitted values with the source-equivalent context-manager error.
An implementation may choose OnceLock-backed handles instead of literal static
initialization, but all aliases must reference the same state object.

ExplicitX64Mode follows the source IntEnum behavior: canonical Rust values
are Warn, Error, and Allow; parser input may be the lowercase strings warn,
error, and allow, or an enum value. Other types or strings are rejected.
NumpyDtypePromotion accepts only the strings standard and strict, or its enum
values. bool_state accepts an actual Rust bool; it must not coerce integers or
strings. This avoids broad Python bool() conversion at the Rust public
boundary while preserving the source bool-state intent.

For source-compatible registry updates, invalid enum input reports the source
family's diagnostic (including allowed values and received type/value), while
Rust callers may inspect the structured ConfigError variant. The initial state
errors are:

- UnknownOption { name } (source: AttributeError("Unrecognized config option:
  {name}"));
- DuplicateOption { name } (source: Exception("Config option {name} already
  defined"));
- InvalidBool { name, value };
- InvalidEnum { name, allowed, value };
- MissingContextValue { name } when an enum state is scoped without an
  argument.

The display layer should preserve source wording where observable by tests;
callers should match structured variants rather than parse display strings.

## Environment and initialization

The source factories read uppercase environment variables before registering a
state (JAX_ENABLE_X64, JAX_EXPLICIT_X64_DTYPES, and
JAX_NUMPY_DTYPE_PROMOTION). For the bool variable, source bool_env accepts
case-insensitive y, yes, t, true, on, 1, n, no, f, false, off, and 0; any
other value raises ValueError naming the variable. The first Rust stage must
either implement this three-variable initialization with exact parsers, or
expose an explicit initialization/provider result that reports environment
handling as pending. It
must not read environment values once per value() call, and an invalid value
must fail state construction before registration. Environment handling for all
other options remains staged.

If initialization is fallible, use a one-time initialization result rather than
a partially registered singleton. Tests must be able to construct an isolated
Config with explicit defaults so global process state does not leak between
tests. The production singleton and test registries must still use the same
State<T> semantics.

## Focused acceptance tests

The first Rust tests should be small and state-focused; broad array, JIT, AD,
and backend tests remain staged with their callers:

1. Three defaults are x32/Warn/Standard; metadata has JIT and trace bits set.
2. Global update parses before mutation, invokes the global hook once, and is
   visible outside a local scope.
3. Invalid bool/enum input leaves global value, local value, and hook log
   unchanged; unknown and duplicate names return expected errors.
4. enable_x64.with_default() enters true, nested explicit values restore in
   LIFO order, and a panic caught by catch_unwind restores the prior value.
5. Enum states require an argument; lowercase string forms and enum forms parse,
   while unrelated strings/types fail.
6. Two threads can hold conflicting x64/promotion contexts concurrently; each
   observes its own value and the other thread's global fallback is unchanged.
7. A global update during a local override changes only the fallback; after
   guard drop the new global is visible.
8. Hook order is construction/global update, local enter, local restore; the
   restore callback receives None when no previous local value exists.
9. JIT and trace snapshots include current x64, explicit-mode, and promotion
   values and are deterministic; excluded states do not appear.
10. Dtype integration is provider-driven: a test adapter maps live config into
    an explicit DtypeConfig, and no test relies on a hard-coded global
    false/standard fallback.

## Staged source map

After this foundation, implementation may proceed in source order: complete
the generic factories and remaining option catalog; add public top-level
exports; connect jax_jit and tracing hooks; then port config consumers in
dtypes.py, core.py, and typing.py. Native compute/array kernels and Abseil
integration are separate boundaries. Any missing provider must remain an
explicit capability gap in tests and documentation rather than a successful
stub.

