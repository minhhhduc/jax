# Config wrapper review

Status: bounded review of the Rust wrapper slice; native integration and the
remaining `config.py` surface stay active. Baseline is JAX 0.12.1,
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`.

## Findings

### P1 — failed local enter is rolled back by `Drop`

Location: `src/_src/config.rs:695-706, 752-757`.

`enter` calls `swap_local`, records `previous`, sets `entered = true`, and
then invokes the thread-local hook. If that hook returns an error, `enter`
returns `Err` but the manager is still marked entered. When the manager is
dropped, `Drop` calls `finish`, restores the previous slot, and invokes the
restore hook. A hook panic has the same shape and can cause `Drop` to call the
hook again while unwinding; a second panic can abort the process.

The pinned Python source does not call `__exit__` when `__enter__` raises:
`jax/jax/_src/config.py:344-355`. Therefore the local swap remains in place
after a failed enter, and the thread-local hook is not followed by an
automatic restore. The Rust behavior is observable with a fallible hook:

```text
let mut manager = state.with(NativeSlot::Value(Value::Bool(true)))?;
assert!(manager.enter().is_err());
// while manager is alive: local == true (same mutation point)
drop(manager);
// Rust: local == Unset; Python after failed __enter__: local == true
```

A transient independent test (`config_adversarial_tmp.rs`) reproduced the
Rust result and was removed after the check. The smallest parity fix is to
avoid marking the manager as successfully entered until the enter hook
returns `Ok`; a failed enter must not be restored by `Drop` (and must not
retry a fallible hook during unwinding). If the project intentionally keeps
best-effort RAII instead, this needs to remain an explicit, user-visible
parity limitation rather than being described as Python-equivalent.

### P2 — runtime enum parsing loses source diagnostics and bypasses the source enum protocol

Location: `src/_src/config.rs:782-792, 828-851, 922-941`.

The three-state registration uses `enum_state_parser`, which delegates to a
provider-specific `TryInto<E>` and reports the generic message
`native enum conversion failed`. The source `enum_class_state` parser at
`jax/jax/_src/config.py:693-703` accepts a string or the exact enum class and
reports the received value/type through source-shaped errors. The Rust
`SourceEnum` implementations are present but are not used by
`enum_state_parser`; the existing tests only assert that invalid updates
error, not that their diagnostics preserve the source family/value details.

For example, an invalid string or a non-enum provider value reaches the
generic conversion error instead of an error identifying the invalid value,
the enum class, or the accepted source forms. This is separate from the
approved opaque native boundary: keep the existing `ExplicitX64Mode` and
`NumpyDtypePromotion` identities, but route the state parser through a
verified source-aware codec (or preserve equivalent structured details in
the provider conversion error) before mutation.

## Confirmed behavior

- `State<P>` remains raw and delegates `value`, global/local reads, swaps, and
  raw `set_global` to `NativeConfigProvider`; `Config::update` parses the
  original input before provider mutation, then calls the hook.
- Hooks are cloned and called after releasing registry/hook locks, so normal
  update/read paths are reentrant. `NativeSlot::Value(None)` remains distinct
  from `Unset` in provider storage, while both are passed as `None` to a
  thread-local hook during restoration.
- Initial registration order is source order: explicit-x64, promotion, then
  enable-x64. The existing dtype enum identities are reused, and the x64
  context-manager read exception is removed as in the source.
- The focused Rust suite passes: `cargo test --test config_test` (6 tests).
  `cargo test --all-targets` also passed in this checkout.

## Active remainder and evidence limits

No production C/C++ adapter exists. `jax/jaxlib/config.h/.cc` still exposes a
nanobind/Python-object storage boundary with native global/TLS ownership and
GC cleanup, so the deterministic test provider does not prove ABI, ownership,
thread safety, snapshot identity, JIT-cache integration, or Python-free
execution. Do not replace it with a disconnected Rust global/TLS store or a
fake backend.

The top-level `src/lib.rs` does not yet re-export the config API; only
`src/_src/mod.rs` exports the internal module. The complete `config.py`
option catalog, aliases, Abseil/CLI handling, `jax_jit` x64 hook, tracing and
jaxpr consumers, public decorator/function-like macro forms, and top-level
exports remain untranslated. The generic wrapper is also not currently
shareable across threads because its parser/hook trait objects lack
`Send`/`Sync`; this is consistent with the contract's decision to defer
those bounds until a native adapter proves its lifetime and synchronization
rules, but it leaves the native concurrency gate unverified.

## Graph/source evidence

The project-local helper `.degraph/find-local-graph.mjs` found the verified
graphs `jax-v0-12-1-full-reference-20261211` and
`jax-v0-12-1-full-working-20261211`. Both report 285,534 nodes and 355,147
edges at revision
`1b023c38462339b73882e2563159e44a09e4212176c07bad04a3925a7fbb9e00`, with
source `D:/work/projects/rust-jax`. The connected GitNexus registry did not
expose a `rust-jax` repository, so this review relies on direct Rust source
inspection and the focused tests rather than claiming Rust graph coverage.
