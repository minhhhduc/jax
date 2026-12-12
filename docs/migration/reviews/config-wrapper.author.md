# Config wrapper author report

Status: bounded source-derived wrapper slice implemented; native integration
remains active. Baseline is JAX v0.12.1 commit
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`.

## Owned changes

- `src/_src/config.rs`: injected associated-type native provider boundary,
  raw `State<P>` forwarding, source parser/hook ordering, context guard with
  explicit fallible `finish`, config registry/read/update/values, snapshot
  delegation, bool/enum environment parsers, and the first three state
  registrations.
- `src/_src/mod.rs`: one `pub mod config;` export.
- `tests/config_test.rs`: deterministic provider tests for source behavior;
  this provider is test-only and is not a native implementation.
- `docs/migration/contracts/config-native-boundary.md`: updated contract notes
  for the implemented raw/typed split.

## Source parity covered

`jax/jax/_src/config.py:81-117` registry lookup/read/values semantics are
represented, including context-manager read rejection and the
`jax_enable_x64` removal from that rejection set (`config.py:1853-1856`).
`State` construction and `_set` ordering (`249-322`, `305-310`) preserve
parse-before-mutation and mutation-before-global-hook. Context entry/exit
(`324-356`) uses provider `swap_local`/`set_local`, same-thread RAII, and an
explicit fallible restoration method.

The first three options use source defaults, environment names, metadata, and
registration order from `config.py:1755-1797`. `bool_env` follows
`config.py:43-61`; bool state parsing receives the original opaque provider
value through `SourceTruthiness`, rather than narrowing input to Rust bool.
Existing `dtypes.rs` enum identities are reused.

## Verification

Actual commands and results:

- `cargo check --lib` — passed.
- `cargo clippy --lib --tests -- -D warnings` — passed.
- `cargo test --test config_test` — passed, 6 tests.
- `cargo test --test dtypes_test` — passed, 21 tests.
- `rustfmt --edition 2024 src/_src/config.rs tests/config_test.rs src/_src/mod.rs` — passed; no unrelated files were formatted.

The focused tests cover original-input truthiness, Unicode bool-env errors,
source-order registration, context read rules, raw-set bypass, parser-before-
mutation, nested local restoration, valid-None versus unset hook behavior,
snapshot getter delegation, and hook error source propagation with mutation
already applied.

## Active gaps

- No concrete C/C++ adapter or native ABI was added. Real native integration,
  CPython-free value ownership, native GC/lifetime, and cache-key behavior
  remain unverified.
- `Drop` restoration is best effort; callers requiring restoration errors must
  use `StateContextManager::finish()`.
- The complete config option catalog, Abseil integration, decorator/attribute
  macro surface, and native x64 hook are outside this bounded slice.
- No claim is made that the deterministic provider proves thread-safe native
  storage or ABI compatibility.
