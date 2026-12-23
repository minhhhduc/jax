# Canonical decorator-to-macro map

Status: **source-verified inventory; no unverified macro support is claimed**.

This is the canonical lookup required before translating any Python decorator.
It records only (a) decorator/API forms verified in the pinned JAX source and
(b) Rust macros that actually exist in this repository. A missing, ambiguous,
or pending entry means no verified Rust macro exists **yet**; it is not a
permission gate. Requirements R-10/R-11 authorize implementing equivalent
function-like and attribute forms when source/spec behavior is clear. Do not
invent semantics, options, or transformation order. Ask the user only when
meaning or representation cannot be determined from source/spec, not about
ordinary Rust syntax.

Baseline: JAX 0.12.1, tag `jax-v0.12.1`, commit
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`, reference checkout `jax/`.

## Lookup protocol

1. Identify the Python decorator or decorator factory and read its definition
   and callers in the pinned checkout. Record the source path and symbol.
2. Look up the exact decorator/API in this map before writing Rust. Reuse an
   existing Rust function/function-like macro/attribute macro when the table's
   source and Rust evidence match; otherwise implement the equivalent form
   from the source/spec and update the map after review. Shared function and macro logic,
   options/defaults, expression evaluation count/order, hygiene, and stacked
   transformation order must remain the same.
3. If the entry is `unmapped`, implement the equivalent macro forms when the
   source/spec determines their behavior, using existing shared-core and
   project conventions. If it is genuinely ambiguous, isolate and report that
   semantic ambiguity; do not block merely because the Rust macro is new. A
   contract or plan is not implementation and does not count as support.
4. For stacked Python decorators, record the source application order and
   verify the equivalent Rust attribute/function-like forms explicitly. Do not
   assume Rust attribute order from visual order without a test.

## Existing Rust macro inventory

These are the behavior macros currently present in the Rust tree. Their
definitions were verified directly in the cited files. Existing rows below
are function-like macros; the internal registration helper with an attribute
form is recorded separately after this table.

| Upstream Python API/source | Existing Rust macro | Rust evidence | Forms/status |
| --- | --- | --- | --- |
| `jax._src.util._original_func` (`jax/jax/_src/util.py:728-735`) | `jax::_original_func!`; `jax::macros::_src::util::_original_func!` | `src/_src/util.rs`; `src/macros/_src/util.rs`; property runtime/compile fixtures | Shared function/bang returns the actual direct/property/cached callable; only missing ordinary property fget asserts. Cached storage/native collection remain active |
| `jax._src.util.Either` (`jax/jax/_src/util.py:666-692`) | `jax::either_left!`, `jax::either_right!`; `jax::macros::_src::util::either_left!`, `jax::macros::_src::util::either_right!` | `src/_src/util.rs`; `src/macros/_src/util.rs`; `tests/util_either_test.rs` | Bounded typed frozen dataclass with shared left/right constructors, borrowed blank-assertion accessors, and source-shaped custom repr; the source `@property`/`@staticmethod` decorator machinery is not claimed, and dynamic Python object protocols and downstream FlatTree remain active |
| `jax._src.util.pprint_bytes` (`jax/jax/_src/util.py:808-814`) | `jax::pprint_bytes!`; `jax::macros::_src::util::pprint_bytes!` | `src/_src/util.rs`; `tests/util_pprint_bytes_test.rs`; numeric fix review | Shared bool/BigInt/f64 function/bang, exact rational rounding and scaling-before-prefix error order; MLIR callers remain active |
| `jax._src.path.make_jax_dump_dir` (`jax/jax/_src/path.py:50`) | `jax::make_jax_dump_dir!` | `src/_src/path.rs:80` | Function + function-like macro; local filesystem slice only; cloud path behavior remains active |
| `jax._src.compilation_cache_interface.CacheInterface.get` / helper (`jax/jax/_src/compilation_cache_interface.py:23`) | `jax::cache_get!`; `jax::macros::_src::compilation_cache_interface::get!` | `src/_src/compilation_cache_interface.rs:69`; `src/macros/_src/compilation_cache_interface.rs:4` | Trait helper + root and source-shaped function-like macro aliases; verified scoped interface |
| `jax._src.compilation_cache_interface.CacheInterface.put` / helper (`jax/jax/_src/compilation_cache_interface.py:23`) | `jax::cache_put!`; `jax::macros::_src::compilation_cache_interface::put!` | `src/_src/compilation_cache_interface.rs:75`; `src/macros/_src/compilation_cache_interface.rs:7` | Trait helper + root and source-shaped function-like macro aliases; verified scoped interface |
| `jax._src.frozen_dict.FrozenDict` constructor (`jax/jax/_src/frozen_dict.py:18`) | `jax::frozen_dict!` | `src/_src/frozen_dict.rs:283` | Constructor + function-like macro; verified scoped representation differences remain documented |
| `jax._src.monitoring.record_event` and metadata form (`jax/jax/_src/monitoring.py:63`) | `jax::record_event!`, `jax::record_event_with_metadata!` | `src/_src/monitoring.rs:430,443` | Function + function-like macros; verified scoped listener/metadata behavior |
| `jax._src.monitoring.record_event_duration_secs` (`jax/jax/_src/monitoring.py:73`) | `jax::record_event_duration_secs!`, `jax::record_event_duration_secs_with_metadata!` | `src/_src/monitoring.rs:452,467` | Function + function-like macros; verified scoped behavior |
| `jax._src.monitoring.record_event_time_span` (`jax/jax/_src/monitoring.py:84`) | `jax::record_event_time_span!`, `jax::record_event_time_span_with_metadata!` | `src/_src/monitoring.rs:479,498` | Function + function-like macros; verified scoped behavior |
| `jax._src.monitoring.record_scalar` (`jax/jax/_src/monitoring.py:92`) | `jax::record_scalar!`, `jax::record_scalar_with_metadata!` | `src/_src/monitoring.rs:511,526` | Function + function-like macros; verified scoped behavior |
| `jax._src.monitoring.register_event_listener` (`jax/jax/_src/monitoring.py:100`) | `jax::register_event_listener!` | `src/_src/monitoring.rs:536` | Function + function-like macro; verified scoped behavior |
| `jax._src.monitoring.register_event_duration_secs_listener` (`jax/jax/_src/monitoring.py:114`) | `jax::register_event_duration_secs_listener!` | `src/_src/monitoring.rs:541` | Function + function-like macro; verified scoped behavior |
| `jax._src.monitoring.register_event_time_span_listener` (`jax/jax/_src/monitoring.py:107`) | `jax::register_event_time_span_listener!` | `src/_src/monitoring.rs:546` | Function + function-like macro; verified scoped behavior |
| `jax._src.monitoring.register_scalar_listener` (`jax/jax/_src/monitoring.py:120`) | `jax::register_scalar_listener!` | `src/_src/monitoring.rs:551` | Function + function-like macro; verified scoped behavior |
| `jax._src.monitoring.clear_event_listeners` (`jax/jax/_src/monitoring.py:147`) | `jax::clear_event_listeners!` | `src/_src/monitoring.rs:556` | Function + function-like macro; verified scoped behavior |
| `jax._src.monitoring.get_event_listeners` (`jax/jax/_src/monitoring.py:137`) | `jax::get_event_listeners!` | `src/_src/monitoring.rs:561` | Function + function-like macro; verified scoped behavior |
| `jax._src.monitoring.get_event_duration_listeners` (`jax/jax/_src/monitoring.py:127`) | `jax::get_event_duration_listeners!` | `src/_src/monitoring.rs:566` | Function + function-like macro; verified scoped behavior |
| `jax._src.monitoring.get_event_time_span_listeners` (`jax/jax/_src/monitoring.py:132`) | `jax::get_event_time_span_listeners!` | `src/_src/monitoring.rs:571` | Function + function-like macro; verified scoped behavior |
| `jax._src.monitoring.get_scalar_listeners` (`jax/jax/_src/monitoring.py:142`) | `jax::get_scalar_listeners!` | `src/_src/monitoring.rs:576` | Function + function-like macro; verified scoped behavior |
| `jax._src.monitoring.unregister_event_listener` (`jax/jax/_src/monitoring.py:172`) | `jax::unregister_event_listener!` | `src/_src/monitoring.rs:581` | Function + function-like macro; verified scoped behavior |
| `jax._src.monitoring.unregister_event_duration_listener` (`jax/jax/_src/monitoring.py:156`) | `jax::unregister_event_duration_listener!` | `src/_src/monitoring.rs:586` | Function + function-like macro; verified scoped behavior |
| `jax._src.monitoring.unregister_event_time_span_listener` (`jax/jax/_src/monitoring.py:164`) | `jax::unregister_event_time_span_listener!` | `src/_src/monitoring.rs:591` | Function + function-like macro; verified scoped behavior |
| `jax._src.monitoring.unregister_scalar_listener` (`jax/jax/_src/monitoring.py:180`) | `jax::unregister_scalar_listener!` | `src/_src/monitoring.rs:596` | Function + function-like macro; verified scoped behavior |

The two `impl_*` macros in `src/_src/monitoring.rs` are Rust implementation
helpers, not public translations of Python decorators or API calls, so they are
not mapped as user-facing forms.

## Config helper function-like forms

These source-facing helpers are ordinary functions and verified thin bang-macro
forwards. They are not attribute macros or generic context-manager decorators.
Generic provider/enum parameters use the documented `P; value` and
`P, E; value[, validator]` macro syntax where associated types cannot be
inferred; the remaining forms infer their generic parameters from arguments.

| Upstream Python API/source | Rust function | Rust function-like macro | Forms/status |
| --- | --- | --- | --- |
| `jax._src.config.parse_bool_value` (`jax/jax/_src/config.py:43-61`) | `jax::_src::config::parse_bool_value` | `jax::macros::_src::config::parse_bool_value!` | verified function + bang forward |
| `jax._src.config.bool_state` parser path (`jax/jax/_src/config.py:374-489`) | `jax::_src::config::bool_state_parser` | `jax::macros::_src::config::bool_state_parser!` | verified source helper + bang forward; `P; value` |
| `jax._src.config.enum_class_state` parser path (`jax/jax/_src/config.py:642-703`) | `jax::_src::config::enum_state_parser` | `jax::macros::_src::config::enum_state_parser!` | verified source helper + bang forward; `P, E; value` |
| `jax._src.config.enum_class_state` parser path with `extra_validator` (`jax/jax/_src/config.py:693-703`) | `jax::_src::config::enum_state_parser_with_validator` | `jax::macros::_src::config::enum_state_parser_with_validator!` | verified source helper + bang forward; `P, E; value, validator` |
| `jax._src.config.bool_env` (`jax/jax/_src/config.py:43-61`) | `jax::_src::config::bool_env` | `jax::macros::_src::config::bool_env!` | verified function + bang forward |
| `jax._src.config.bool_env_from` (Rust source helper for injected lookup) | `jax::_src::config::bool_env_from` | `jax::macros::_src::config::bool_env_from!` | verified function + bang forward; lookup expression once |
| Enum constructor/error path in `jax._src.config.enum_class_state` (`jax/jax/_src/config.py:693-703`) | `jax::_src::config::parse_enum_class` | `jax::macros::_src::config::parse_enum_class!` | verified Rust source helper + bang forward |
| Source registrations for `explicit_x64_dtypes`, `numpy_dtype_promotion`, and `enable_x64` (`jax/jax/_src/config.py:1771-1856`) | `jax::_src::config::register_initial_states` | `jax::macros::_src::config::register_initial_states!` | verified Rust source helper + bang forward; provider remains required |
| Same source registrations with injected lookup | `jax::_src::config::register_initial_states_from` | `jax::macros::_src::config::register_initial_states_from!` | verified Rust source helper + bang forward; lookup expression once |

## Internal decorator registration with verified Rust forms

This source helper is not a transformation implementation and does not claim
that custom JVP/VJP behavior is translated. It preserves the source class
registration/token identity contract. Native Rust tokens use `TypeId`, while
attribute-generated source tokens use a nongeneric source-family key shared by
all generic Rust monomorphizations; display names are metadata only.

| Upstream Python API/source | Rust attribute macro | Rust function | Rust function-like macro | Rust evidence | Forms/status |
| --- | --- | --- | --- | --- | --- |
| `jax._src.custom_api_util.register_custom_decorator_type` (`jax/jax/_src/custom_api_util.py:18-20`) | `jax::_src::custom_api_util::register_custom_decorator_type` | `jax::_src::custom_api_util::register_custom_decorator_type` with explicit `ClassToken` | `jax::macros::_src::custom_api_util::register_custom_decorator_type!` | `src/_src/custom_api_util.rs`; `jax-macros/src/lib.rs`; `src/macros/_src/custom_api_util.rs`; `tests/custom_api_util_test.rs` | verified attribute/function/bang identity, idempotent identity-keyed registration, distinct source-span/`TypeId` identity, display-metadata first-wins policy, and transparent GAT forwarding; custom_jvp/custom_vjp wrappers remain unmapped |

## Verified source decorator mechanisms

These Python decorators occur in translated source but are not JAX public
decorator APIs. Cache mechanisms below remain source-specific; dataclass and
property rows use shared attributes within the documented bounds. This does
not establish a Python descriptor runtime or cached-value implementation.

| Python decorator | Definition evidence | Verified Rust mechanism | Macro status |
| --- | --- | --- | --- |
| `functools.cache` | `jax/jax/_src/deprecations.py:50` | `DeprecationLookup.cached: RefCell<HashMap<String, Arc<T>>>` in `src/_src/deprecations.rs:86`; successful values are cached and failed lookups are not | No general cache macro; source-specific manual cache remains under review for warning/filter parity |
| `jax._src.util.immutable` | `jax/jax/_src/util.py:346-372` | `#[jax::_src::util::immutable]` plus `jax::_src::util::immutable` / `jax::macros::_src::util::immutable!`; shared `immutable_*` runtime helpers in `src/_src/util.rs` | Verified same-type decorator identity, Arc identity-preserving deepcopy, `None` state, ignored state restore, private field guard, and exact Unicode-aware AttributeError diagnostics; interning remains caller-owned |
| `dataclasses.dataclass(slots=True)` | `jax/jax/_src/deprecations.py:89` | Shared `#[dataclass]` generates `DeprecationState` construction, default, equality and Python boolean repr; function/bang constructor forwards share the implementation | Integrated at `8d7c8b0`; independent macro review accepted. Fresh 559-test workspace and isolated-index gates pass; reflection and arbitrary dataclass semantics remain active |
| `dataclasses.dataclass(frozen=True, slots=True)` | `jax/jax/_src/sourcemap.py:36` | Integrated private fields, list/tuple-preserving sequence handles, live aliases, source-shaped repr, JSON behavior and source-specific hash; shared dataclass application is integrated at `37198d7` and JSON/value/hash behavior at `5070252` | Bounded SourceMap value/JSON/hash behavior is covered; provider and general dataclass reflection remain active |
| `dataclasses.dataclass(frozen=True, slots=True)` | `jax/jax/_src/source_info_util.py:100` | Shared attribute enforces private fields while preserving reviewed NameStack constructors, equality/hash/repr | Integrated bounded `init/eq/hash/repr = preserve` mode; source-defined operations remain explicit. No new graph closure before fresh gates |
| `dataclasses.dataclass(frozen=True, slots=True)` | `jax/jax/_src/core.py`, `GenericEffect` | Same shared preserve mode retains primitive identity and current-name repr | Integrated bounded macro application; dataclass reflection, slots replacement identity and arbitrary runtime descriptors remain active |
| `classmethod` | `jax/jax/_src/sourcemap.py:46` | `SourceMap::from_json` associated function plus bounded `jax::macros::_src::sourcemap::SourceMap::from_json!` and `to_json!` forwards in `src/_src/sourcemap.rs` / `src/macros/_src/sourcemap.rs` | Function-like facade verified for the existing implementation; no general decorator macro, subclass binding, or factory semantics claimed |
| `property` (`Store.property`) | `jax/jax/_src/linear_util.py`, `Store.val` | `#[jax::_src::linear_util::property]` preserves the fallible getter and emits a typed original-callable descriptor; shared implementation in `jax-macros/src/lib.rs`, also re-exported through `jax::_src::util` | Bounded read-only attribute verified with method lifetimes/where clauses, twelve invalid grammar fixtures and custom target layout; exact Store subtree closed after integrated gates in foundation-safe receipt |
| `property` (`EqualStore.property`) | `jax/jax/_src/linear_util.py`, `EqualStore.val` | Same shared attribute, retaining one-level Store delegation and getter return identity | Exact EqualStore subtree closed by foundation-safe receipt; no native class collector or arbitrary Python descriptor lookup claim |
| `functools.cached_property` unwrapping only | `jax/jax/_src/util.py:733-734` | Typed cached-callable metadata returns the actual stored callable without an ordinary-property missing-getter assertion | No cached_property attribute, cache storage/invalidation or native stacking implementation; those source frontiers remain active |

### Dtype-specific source decorator mappings

These rows are limited to decorators actually present in the pinned
`jax/jax/_src/dtypes.py`; they do not establish a generic export or cache
decorator.

| Python decorator/source symbol | Rust mapping | Evidence/status |
| --- | --- | --- |
| `@export` on `extended`, `prng_key`, `canonicalize_dtype`, `scalar_type_of`, `TypePromotionError`, `result_type` (`dtypes.py:53,69,410,446,815,1128`) | Preserved `pub` types/functions in `src/_src/dtypes.rs`; forwarding bang forms in `src/macros/_src/dtypes.rs` for callable helpers | Implemented source-specific mapping; no runtime decorator is claimed |
| `@functools.cache` on private `_canonicalize_dtype` (`dtypes.py:375`) | No cache claim for the private canonicalization helper | Explicitly unmapped active remainder; the closed Rust canonicalizer is not presented as a generic decorator or equivalent cache |
| `@functools.cache` on public `short_dtype_name` (`dtypes.py:1242`) | Source-specific `OnceLock<Mutex<HashMap<DtypeResult, String>>>` in `src/_src/dtypes.rs` | Implemented bounded cache keyed by complete builtin/extended dtype value and owner identity; no generic cache macro |
| `@cache(max_size=512, trace_context_in_key=False)` on private `_least_upper_bound` (`dtypes.py:553`) | Private bounded `HashMap` + recency queue in `src/_src/dtypes.rs`; no public decorator/macro | Implemented source-specific 512-entry LRU for represented promotion nodes; key includes promotion/x64/catalog/order/duplicates, successful values only; generic cache decorators and raw coercion remain active |

## Source-verified JAX decorator APIs

The following entries are real decorator/decorator-factory forms in the pinned
source. No corresponding Rust attribute macro currently exists in this
repository. Every row is therefore explicitly `unmapped`: implementation is
required before support can be claimed, but source-defined behavior may be
implemented under R-10/R-11.

| Python decorator/API | Definition evidence | Rust attribute macro | Rust function-like macro | Status |
| --- | --- | --- | --- | --- |
| `jax.jit` | `jax/jax/_src/api.py:154-354` | none | none | unmapped; implement from source/spec |
| `jax._src.util.set_module` | `jax/jax/_src/util.py:740-745`; representative callers `jax/jax/_src/tree_util.py:31`, `jax/jax/_src/buffer_callback.py:32`, and `jax/jax/_src/dtypes.py:51` | none; `jax-macros/src/lib.rs` has no generic metadata-setting attribute (only the existing bounded attributes) | `jax::macros::_src::util::set_module!` / `jax::set_module!`; shared function `src/_src/util.rs::set_module` and `SetModuleFactory` | function/factory and bang forwarding implemented; arbitrary `CoreIrValue` module, `None` no-op, same-callable identity, and provider errors are tested in `tests/util_wraps_test.rs`; required attribute form remains pending |
| `jax.grad` | `jax/jax/_src/api.py:409` | none | none | unmapped; implementation required |
| `jax.value_and_grad` | `jax/jax/_src/api.py:486` | none | none | unmapped; implementation required |
| `jax.jacfwd` | `jax/jax/_src/api.py:705` | none | none | unmapped; implementation required |
| `jax.jacrev` | `jax/jax/_src/api.py:790` | none | none | unmapped; implementation required |
| `jax.vmap` | `jax/jax/_src/api.py:1002` | none | none | unmapped; implementation required |
| `jax.pmap` | `jax/jax/_src/pmap.py:58` | none | none | unmapped; implementation required |
| `jax.shard_map` | `jax/jax/_src/shard_map.py:91` | none | none | unmapped; implementation required |
| `jax.smap` | `jax/jax/_src/shard_map.py:170` | none | none | unmapped; implementation required |
| `jax.make_jaxpr` | `jax/jax/_src/api.py:2207-2225` | none | none | unmapped; implementation required |
| `jax.custom_jvp` | `jax/jax/_src/custom_derivatives.py:87` | none | none | unmapped; implementation required |
| `jax.custom_vjp` | `jax/jax/_src/custom_derivatives.py:526` | none | none | unmapped; implementation required |
| `jax.custom_gradient` | `jax/jax/_src/custom_derivatives.py:1339` | none | none | unmapped; implementation required |
| `jax.checkpoint` / `jax.remat` | `jax/jax/_src/ad_checkpoint.py:202,393` | none | none | unmapped; implementation required |
| `jax.named_call` | `jax/jax/_src/api.py:2745` | none | none | unmapped; implementation required |
| `jax.named_scope` | `jax/jax/_src/api.py:2779` | none | none | unmapped; implementation required |
| `jax.ensure_compile_time_eval` | `jax/jax/_src/core.py:1686` | none | none | unmapped; context/decorator semantics require a contract |
| `jax.default_matmul_precision` | `jax/jax/_src/config.py:1913` | none | none | unmapped; context/decorator semantics require a contract |
| `jax.custom_batching.custom_vmap` | `jax/jax/_src/custom_batching.py:51` | none | none | unmapped; implementation required |
| `jax.custom_batching.sequential_vmap` | `jax/jax/_src/custom_batching.py:373` | none | none | unmapped; implementation required |
| `jax.custom_partitioning` | `jax/jax/_src/custom_partitioning.py:240` | none | none | unmapped; implementation required |
| `jax.experimental.shard_map.shard_map` | `jax/jax/experimental/shard_map.py:19` | none | none | unmapped/deprecated wrapper; inspect source before translation |
| `jax.profiler.annotate_function` | `jax/jax/_src/profiler.py:543` | none | none | unmapped; implementation required |
| `jax.sharding.Mesh` | `jax/jax/_src/mesh.py:239` | none | none | unmapped; context-decorator semantics require a contract |
| `jax.sharding.auto_axes` / `jax.sharding.explicit_axes` | `jax/jax/_src/pjit.py:2995,3037` | none | none | unmapped; implementation required |
| `jax.tree_util.Partial` | `jax/jax/_src/tree_util.py:535` | none | none | unmapped; implementation required |
| `jax.tree_util.register_pytree_node_class` | `jax/jax/_src/tree_util.py:353` | `jax::_src::tree_util::register_pytree_node_class` | `jax::macros::_src::tree_util::register_pytree_node_class!` | verified typed trait/function/bang/attribute forms, inventory-backed automatic concrete registration, duplicate `ValueError`, and explicit `ClassToken` identity; generic attributes intentionally rejected |
| `jax.tree_util.register_pytree_with_keys_class` | `jax/jax/_src/tree_util.py:993` | `jax::_src::tree_util::register_pytree_with_keys_class` | `jax::macros::_src::tree_util::register_pytree_with_keys_class!` | verified keyed trait/function/bang/attribute forms, optional plain-flatten selection, inventory-backed automatic concrete registration, duplicate `ValueError`, and explicit `ClassToken` identity; generic attributes intentionally rejected |
| `jax.tree_util.register_dataclass` | `jax/jax/_src/tree_util.py:1042` | `jax::_src::tree_util::register_dataclass` | `jax::macros::_src::tree_util::register_dataclass!` | verified typed data/meta/drop field metadata, function/bang/attribute forms, inventory-backed concrete registration, duplicate validation, and typed flatten/unflatten hooks; dynamic Python field reflection remains active |
| `jax.tree_util.register_static` | `jax/jax/_src/tree_util.py:1245` | none | none | unmapped; implementation required |
| `jax.enable_checks` | `jax/jax/_src/config.py:1240` | none | none | unmapped; implementation required |
| `jax.debug_key_reuse` | `jax/jax/_src/config.py:1245` | none | none | unmapped; implementation required |
| `jax.debug_nans` | `jax/jax/_src/config.py:1329` | none | none | unmapped; implementation required |
| `jax.legacy_prng_key` / `jax.enable_custom_prng` | `jax/jax/_src/config.py:1445,1453` | none | none | unmapped; implementation required |
| `jax.explicit_x64_dtypes` | `jax/jax/_src/config.py:1771` | none | none | unmapped; implementation required |
| `jax.numpy_dtype_promotion` | `jax/jax/_src/config.py:1788` | none | none | unmapped; implementation required |
| `jax.numpy_rank_promotion` | `jax/jax/_src/config.py:1897` | none | none | unmapped; implementation required |

This table intentionally does not turn test-only decorators (`jtu.*`,
`parameterized.*`, `pytest.*`, `unittest.*`) or third-party decorators into JAX
API mappings. A worker translating those files must still classify them and
report the Rust test/tool equivalent; no JAX macro support is implied.

## Core shape and memory function-like forms

These seven forms are direct forwards to the canonical bounded `core`
functions. They contain no independent protocol logic or eager fallback.

| Upstream Python API/source | Rust function | Rust function-like macro | Rust evidence | Forms/status |
| --- | --- | --- | --- | --- |
| `jax._src.core.is_symbolic_dim` (`jax/jax/_src/core.py:3184-3190`) | `jax::_src::core::is_symbolic_dim` | `jax::macros::_src::core::is_symbolic_dim!` | `src/_src/core.rs`; `src/macros/_src/core.rs` | verified direct forward |
| `jax._src.core.is_constant_dim` (`jax/jax/_src/core.py:3192-3201`) | `jax::_src::core::is_constant_dim` | `jax::macros::_src::core::is_constant_dim!` | `src/_src/core.rs`; `src/macros/_src/core.rs` | verified direct forward |
| `jax._src.core.is_dim` (`jax/jax/_src/core.py:3203-3204`) | `jax::_src::core::is_dim` | `jax::macros::_src::core::is_dim!` | `src/_src/core.rs`; `src/macros/_src/core.rs` | verified direct forward |
| `jax._src.core.canonicalize_shape` (`jax/jax/_src/core.py:2076-2091`) | `jax::_src::core::canonicalize_shape` | `jax::macros::_src::core::canonicalize_shape!` | `src/_src/core.rs`; `src/macros/_src/core.rs` | verified direct forward |
| `jax._src.core.canonicalize_dim` (`jax/jax/_src/core.py:2093-2102`) | `jax::_src::core::canonicalize_dim` | `jax::macros::_src::core::canonicalize_dim!` | `src/_src/core.rs`; `src/macros/_src/core.rs` | verified direct forward |
| `jax._src.core.mem_kind_to_space` (`jax/jax/_src/core.py:1879-1882`) | `jax::_src::core::mem_kind_to_space` | `jax::macros::_src::core::mem_kind_to_space!` | `src/_src/core.rs`; `src/macros/_src/core.rs` | verified direct forward |
| `jax._src.core.mem_space_to_kind` (`jax/jax/_src/core.py:1885-1898`) | `jax::_src::core::mem_space_to_kind` | `jax::macros::_src::core::mem_space_to_kind!` | `src/_src/core.rs`; `src/macros/_src/core.rs` | verified direct forward |

## Primitive callback registration forms

The pinned setters are used both as ordinary methods and as decorators (for
example `ad_util.py:43`, `ad_checkpoint.py:558`, and
`buffer_callback.py:192`). The Rust registration and direct invocation
helpers below share one implementation and preserve callback-handle identity.
They do not claim an attribute macro, automatic module registration, extracted
callable getter, binding, or tracing support.

| Upstream Python API/source | Rust function | Rust function-like macro | Rust evidence | Forms/status |
| --- | --- | --- | --- | --- |
| `Primitive.def_impl` / `Primitive.def_abstract_eval` / `Primitive.def_effectful_abstract_eval` / `Primitive.def_effectful_abstract_eval2` (`jax/jax/_src/core.py:686-700`) | `primitive_def_impl`, `primitive_def_abstract_eval`, `primitive_def_effectful_abstract_eval`, `primitive_def_effectful_abstract_eval2` | Matching `primitive_def_* !` forwards under `jax::macros::_src::core` | `src/_src/core.rs`; `src/macros/_src/core.rs`; `tests/core_primitive_callbacks_test.rs` | verified raw callback registration and exact `Arc` return identity; Python-style attribute/module registration remains active |
| Primitive implementation/abstract invocation boundary (`core.py:706-712`, `729-744`) | `primitive_call_impl`, `primitive_abstract_eval` | `primitive_call_impl!`, `primitive_abstract_eval!` | Same files and focused tests | verified callback snapshot, fresh ordered kwargs, raw/effect policy phases; bind/trace/lowering remain active |

## Reviewed utility and native-version function forms

These are ordinary function forwards, not Python decorator replacements.
Functions live in `src/_src/util.rs`, their bang forms in
`src/macros/_src/util.rs`, and the namespace alias is
`jax::macros::_src::util`. Every listed bang form calls the same function
through `$crate` with each input expression appearing once.

| Upstream `jax._src.util` API | Rust function and same-named bang form | Evidence and bounded status |
| --- | --- | --- |
| `unzip2`, `unzip3`, `subvals`, `split_list`, `split_list_checked`, `partition_list`, `merge_lists`, `subs_list` | Same names under `jax::_src::util` and the macro namespace | `util-sequences-fix-round1.review.md`; reviewed sequence slice, with typed values and explicit cloning adaptation |
| `subs_list2`, `concatenate`, `flatten`, `unflatten`, `tuple_insert`, `tuple_delete`, `tuple_update`, `ceil_of_ratio` | Same names under `jax::_src::util` and the macro namespace | `util-sequences-round2.review.md` and `util-bool-index.review.md`; reviewed pure helper slice; `flatten` remains a function alias |
| `wrap_name`, `canonicalize_axis`, `canonicalize_axis_tuple` | Same names under `jax::_src::util` and the macro namespace | `util-axis-fix-round1.review.md` and `util-index-diagnostics.review.md`; reviewed axis/name slice; tuple macro accepts the source default or explicit `allow_duplicate` and shares the option core |
| `stable_unique` | `stable_unique`, `stable_unique_protocol`, `stable_unique_fallible`, with matching bang forms under the same namespaces | `util-ordered-collections-fix-round1.review.md`; eager ordered unique values, static adapter and fallible hash/equality/iterator forms share their documented cores |

The cited review artifacts are in `docs/migration/reviews/`. Their scoped
acceptance does not cover untranslated callers, arrays, native providers, or
the entire utility module. `ordered_set!`, `ordered_set_protocol!`, and
`fallible_ordered_set!` also have bounded constructor/protocol review in
`util-ordered-collections-fix-round1.review.md`. The `OrderedSet` class
subtree is not included in the separate `stable_unique` graph transaction;
no whole-util or caller completion follows from these macro mappings.

`jax._src.lib.check_jaxlib_version` maps to
`jax::_src::lib::check_jaxlib_version` and
`jax::macros::_src::lib::check_jaxlib_version!`, implemented in
`src/_src/lib/mod.rs` and `src/macros/_src/lib/mod.rs`. The bounded
`lib-version.review.md` verifies the shared function/macro version gate;
native bootstrap remains active.

## Pending mapping policy

The reviewed `jax._src.source_info_util.new_name_stack` constructor maps to
`jax::_src::source_info_util::new_name_stack()` and
`new_name_stack_with_name(name)`, with shared-core
`jax::macros::_src::source_info_util::new_name_stack!()` / `!(name)` forms in
`src/macros/_src/source_info_util.rs`. The source-info focused tests cover
constructor parity and expression forwarding. Its function mapping is separate
from the bounded dataclass attribute now integrated; neither completes native
source-info context or general dataclass reflection.

Internal Rust attributes now include
`custom_api_util.register_custom_decorator_type`, bounded `property` and
bounded `dataclass`; there are still no verified
public JAX transformation attribute-macro mappings. A future public mapping
may be added only after source evidence, an actual Rust macro implementation,
shared-core parity, concrete option/default behavior, and stacked-order tests
exist. A planned or named macro does not count as support, but its absence does
not block an authorized implementation when source/spec behavior is clear.
Escalate only a genuine semantic or representation ambiguity.

Canonical references: every translator, coordinator, and reviewer prompt must
point to this file before discussing decorator translation. Requirements R-10
and R-11 and [API/macro architecture](../architectures/api-macros.md) remain
the governing project contract.
