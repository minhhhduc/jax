# Config wrapper fix round-1 review

Status: bounded re-review of the prior P1/P2 findings only. The source
baseline is JAX 0.12.1,
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`.

## Prior findings addressed

### P1 — resolved: failed local-enter lifecycle

`src/_src/config.rs:699-738, 767-772` now records the swapped previous slot
but leaves `auto_drop` disabled until the enter hook succeeds. A hook `Err`
or panic therefore leaves the native local value installed and does not cause
`Drop` to call the hook again while unwinding, matching Python's failed
`__enter__` behavior (`jax/jax/_src/config.py:344-355`). The previous slot is
retained for an explicit `finish`.

`finish` disables `auto_drop` before either `set_local` or the restoration
hook. Provider restoration failures, hook failures, and panics therefore do
not trigger a second restoration attempt; the previous slot remains available
for an explicit retry. `ConfigError::source()` still exposes provider, parse,
and hook causes.

The 11 focused tests cover failed-enter/manual-finish, panicking-enter/no
retry, provider restoration failure, and existing nesting/order behavior. A
transient independent test also confirmed successful nested managers dropped
in LIFO order restore inner then outer then the global fallback.

### P2 — resolved in production: source-aware enum codec

`SourceEnumInput`/`SourceEnumValue` and
`enum_state_parser_with_validator` (`src/_src/config.rs:797-843`) now avoid
generic `TryInto` diagnostics. Strings go through `SourceEnum::from_source_str`
and use `python_repr` for invalid constructor values; exact enum instances are
preserved and run `extra_validator`; the string branch returns before that
validator, matching `enum_class_state` (`jax/jax/_src/config.py:693-703`).
Other provider values use provider-supplied source text and type names in the
TypeError-shaped message. Initial registration still uses the existing dtype
enum identities and source order.

## Remaining bounded issue: test/provider source text contract (P2)

The production parser correctly prints the `repr`/type text supplied by the
provider, but the deterministic `Value` provider in `tests/config_test.rs`
still supplies Rust spellings for a wrong-class bool (`"true"`, `"bool"`).
The source f-string uses `str(new_val)` and `str(type(new_val))`, so the
source-shaped text for `True` is `got True of type <class 'bool'>.`. A
transient source-derived assertion reproduced the current output:

```text
new enum value must be an instance of <enum 'NumpyDtypePromotion'>, got true of type bool.
```

This is a provider/test-fixture contract gap, not a request for a Python
runtime or a closed dynamic-value model. The `SourceEnumValue::Other` contract
should explicitly require the source `str` value text and source type text
(while invalid strings continue to use source `repr`), and the deterministic
provider test should exercise the exact `True`/`<class 'bool'>` distinction.
Until a native provider supplies those forms, exact wrong-class diagnostic
parity remains unverified.

## Verification and scope

- `cargo test --test config_test --quiet`: 11 passed.
- `cargo fmt --all -- --check`: passed.
- `cargo clippy --lib --tests -- -D warnings`: passed.
- `cargo test --all-targets --quiet`: all reported target groups passed; the
  expected cluster-environment error logs were non-failing test output.
- No production, graph, index, or persisted-state changes were made. The
  transient nested-drop and diagnostic checks were removed.

Native C/C++ provider/ABI integration, the full `config.py` catalog, public
exports/macros, tracing/JIT consumers, and cache integration remain explicit
active scope outside this re-review. The fresh Rust index receipt is not a
global freshness claim; no index refresh or graph mutation was performed.
