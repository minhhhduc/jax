# Config wrapper fix round 1 author report

Status: P1/P2 review fixes implemented in the bounded provider-backed config
slice. Native C/C++ integration remains active and is not claimed complete.

## Fixes

### P1: failed local enter lifecycle

`StateContextManager` now records the previous native slot immediately after
`swap_local`, but enables automatic `Drop` restoration only after the enter
thread-local hook returns successfully. A hook error or panic therefore leaves
the native local mutation in place, matching Python's behavior when
`__enter__` raises; `Drop` will not retry the hook during unwinding. The
previous slot remains available to an explicit `finish`, which restores it and
invokes the source-shaped callback.

`finish` disables automatic Drop before provider restoration or callback
execution. Provider or hook failures do not trigger a second restore attempt;
the previous slot is retained for an explicit retry where meaningful. This is
still an explicit Rust parity boundary because `Drop` cannot return an error.

### P2: source-aware enum parsing

`SourceEnumInput`/`SourceEnumValue` route original provider values through the
source enum protocol. Strings use `SourceEnum::from_source_str`, exact enum
instances are preserved, and other values report source representation and
type. `enum_state_parser_with_validator` preserves the source quirk where the
string branch returns before `extra_validator`, while exact enum instances run
the validator. Existing `dtypes.rs` enum identities remain the only enum
types.

## Focused regression tests

`tests/config_test.rs` now has 11 tests covering:

- failed enter with manual finish and no automatic Drop restore;
- panicking enter hook with exactly one callback and retained local value;
- provider restore failure with Drop retry disabled and preserved error source;
- invalid enum string and wrong-type source diagnostics;
- string enum branch validator bypass;
- existing raw forwarding, parser ordering, source hooks, unset/None,
  snapshots, registration order, and environment behavior.

## Verification

- `cargo fmt --all -- --check` - passed.
- `cargo clippy --lib --tests -- -D warnings` - passed.
- `cargo test --test config_test --quiet` - passed, 11 tests.
- `cargo test --all-targets --quiet` - passed for every target (all reported
  test groups passed; the expected cluster-environment error logs were emitted
  by tests and did not fail the command).

No native adapter, Rust storage fallback, graph/index state, or unrelated
source changes were added.
