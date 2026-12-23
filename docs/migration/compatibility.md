# Declared Rust representation differences

Baseline: JAX 0.12.1, `f89b64d60e936e8612f15d8d5dd0c0003d5007fb`.

This document records language representations used by completed translation slices. A recorded limitation is not, by itself, permission to mark unsupported behavior complete. Outstanding behavior remains active in the progress inventory/working graph.

## Vectorized batch-dimension diagnostics

Source: `jax/_src/interpreters/batching.py`; Rust: `src/_src/interpreters/batching.rs`.

- A custom batch-dimension assertion retains its identity-bearing values without
  invoking provider `repr` while constructing the error. Rust `Display` is
  infallible and therefore shows `<deferred vectorized batch_dims>` until the
  explicit `try_vectorized_batcher_error_message` API requests fallible,
  provider-backed rendering. Builtin `None`/integer tuples render immediately.
- If custom rendering fails, the explicit API returns the provider's original
  `SourceError`; it is not converted into a string or fabricated as an error
  cause. This is a Rust representation difference at the infallible
  `Display` boundary, not a change to the source assertion/equality order.

## FrozenDict

Source: `jax/_src/frozen_dict.py`; Rust: `src/_src/frozen_dict.rs`.

- Python accepts a `Mapping` and copies its items. Rust accepts an owned iterator of key/value pairs; callers clone borrowed source items when they need an independently owned mapping. Interior-mutability wrappers can retain shallow value sharing, just as Python's copy does not deep-copy values.
- Python iteration yields keys. Rust implements key iteration for `&FrozenDict`; its explicit `iter()` method yields pairs and `keys()` yields keys.
- Python missing-key indexing raises `KeyError`. Rust `Index` follows Rust indexing convention and panics on a missing key; `get()` supplies the recoverable `Option` lookup.
- Python `repr` and `str` use Python value formatting. Rust `Debug` and `Display` use the corresponding Rust traits: a string-key example is `FrozenDict({"a": 1})` in Debug and `FrozenDict({a: 1})` in Display. The output is not Python serialization and is not byte-for-byte compatible with Python repr/str.
- Equality and hash equality are insertion-order independent. Rust's numeric hash output is not intended to match Python's process-dependent hash value.
- The initial implementation uses ordered Vec storage, with linear lookup/duplicate replacement; it does not claim Python dict performance.

The focused source/test review accepted these as the declared Rust container contract after explicit documentation and tests. This does not establish JAX tree registration or other untranslated consumers.

## Compilation cache interface

Source: `jax/_src/compilation_cache_interface.py`; Rust: `src/_src/compilation_cache_interface.rs`.

- Python's abstract class becomes a Rust trait with `get` and `put` and an associated error type. Missing values are `Ok(None)`, present values are owned byte vectors, and failures propagate as `Result`.
- The source `_path` annotation is implementer-owned metadata, not an abstract accessor. Rust does not add a required path method, thread-safety bound, or filesystem implementation to this interface.
- A test-only in-memory implementation checks the contract. It is not a translated persistent cache or LRU backend; those source files remain active.

## Monitoring

Source: `jax/_src/monitoring.py`; public exports: `jax/monitoring.py`.

- Callback ownership is represented by `Arc` and callback identity by pointer identity. The initial global API requires `Send + Sync + 'static` callback objects so registration can be held safely across calls and threads. Rust callers adapt captured state using owned/shared values.
- Missing-callback unregistration returns a structured Rust error rather than a Python `AssertionError`.
- The baseline `clear_event_listeners` function replaces three event-listener lists but does not replace the scalar list because `_scalar_listeners` is absent from its global declaration. The Rust translation preserves and tests this observable baseline behavior; it is not silently fixed during translation.
- Ordered metadata, live-list/replacement behavior, and arbitrary-precision integers are tested using pure-Rust `num-bigint` 0.5.1. Macro positional arguments are evaluated before metadata, once each; Python bool values map to integer 0/1. Listener selection and mutation are serialized against list replacement. Focused re-review resolved the four reported cache/monitoring findings; concurrent linearizability was checked in source, without an adversarial multi-thread test.

## Remat policies

Source: `jax/_src/ad_checkpoint.py`; Rust: `src/_src/ad_checkpoint.rs`, with the
case types from `partial_eval.py` in `src/_src/interpreters/partial_eval.rs`.

- A policy is `Arc<dyn Fn(&PolicyCall) -> RematPolicyResult>` because Python
  policies receive `(prim, *avals, **params)` dynamically. `RematPolicyResult`
  is either `Bool` or `Cases`; `ensure_enum` performs the source's
  bool-to-`Saveable`/`Recompute` normalization.
- `Offloadable` carries `src`/`dst` memory-kind strings, matching the source
  NamedTuple; the device-put/reload equations themselves remain untranslated
  with the dispatcher layer.
- `save_from_both_policies` is provided as a policy, and the checked form
  `try_save_from_both_policies` reproduces the source ValueError when a composed
  policy returns a non-boolean decision.
- `remat_p` exposes its jaxpr output avals and positional effects, and the host
  seam evaluates the stored jaxpr (`prevent_cse`, `differentiated`, and the
  policy are carried as params, with policies wrapped in `RematPolicyValue`).
- `remat_jvp` traces `ad.jvp_jaxpr`, detaches its consts as explicit operands
  (source `convert_constvars_jaxpr` + `consts`), extends a tuple
  `prevent_cse` mask, and re-binds `remat` with the tangent jaxpr; a boolean
  `prevent_cse` passes through unchanged.
- `remat_partial_eval_custom_params_updater` partitions tuple `prevent_cse`
  masks with `partition_list` and marks staged params `differentiated`; a
  boolean mask passes through unchanged. `remat_dce` prunes equations/inputs
  with the shared `dce_jaxpr` and keeps the source's all-dead fast path.
- `remat_vmap` batches the stored jaxpr with `batch_jaxpr_axes` (`ZeroIfMapped`
  outputs), exposes consts as operands, prefixes tuple `prevent_cse` masks, and
  registers as a fancy batcher.
- `name_p` is an identity primitive whose `name` parameter is a Rust `String`;
  `checkpoint_name`/`checkpoint_name_fwd` bind it through the host seam, and
  `install_name_rules` registers the source `name_jvp`/`name_batcher` rules
  once per process.
- `partial_eval_jaxpr_stateful`/`partial_eval_jaxpr_custom` accept explicit
  boolean masks instead of the source's `bool | Sequence[bool]` union.
  `Offloadable` decisions report a provider error while `device_put` lowering is
  untranslated instead of silently recomputing. `has_effects` treats every
  effect as effectful because the two internal effect kinds it excludes
  (`NamedAxisEffect`, `InternalMutableArrayEffect`) are not ported yet.

## State discharge scaffolding

Source: `jax/_src/state/discharge.py`; Rust: `src/_src/state/discharge.rs`.

- `DischargeRule` returns `(Vec<Option<CoreIrValue>>, Vec<CoreIrValue>)` for the
  update-per-input and per-result representation (the source uses Python's
  `Sequence[Any | None]` and a value-or-sequence result).
- `Environment` keys `Var`s by allocation identity, matching the other Rust
  variable maps (the aval lives behind a lock).
- `discharged_aval` rebuilds a shaped inner aval from its comparison fields; the
  full `discharge_state` interpreter remains with the untranslated stateful
  tracing layer, and `unconstrain`/`constrain` wait for
  `with_memory_space_constraint`.
