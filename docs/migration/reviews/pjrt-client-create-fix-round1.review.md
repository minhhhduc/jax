# PJRT client create/destroy follow-up review

Review date: 2026-12-12.

Scope: follow-up commit `10ae143`, rechecking the initial client-create review
and its real MinGW C fixture against the pinned PJRT header. This is limited to
client creation/destruction, callback ownership/error transport, and loader
leases; backend selection and later client operations remain outside scope.

## Findings

### P1 — Callback-factory abort policy is an explicit R19 acceptance gate

The follow-up correctly removes the prior fail-open behavior: null callback
error pointers/functions, null factory results, callback panics, and malformed
callback records now fail closed through `fatal_callback_failure`, rather than
returning a null `PJRT_Error*` that PJRT interprets as success. The fixture
covers modes for null pointer, null function, and null materialization, and the
SDK-typed `PJRT_Error_Code_OK` case returns a non-null error pointer that is
observed and released.

However, the pinned header specifies the callback ABI and message-copy
contract, not what a Rust adapter must do when a native callback-error factory
is absent or returns null. The chosen `std::process::abort()` policy is
therefore unresolved source handling under R19. Root has asked the user for a
decision; this review records it as pending and does not claim source
equivalence or permit full client-slice deactivation until resolved.

## Resolved follow-up checks

- Empty option lists now pass a null `create_options` pointer, with a real C
  assertion for the zero-count/null-pointer pair.
- All C offset/size probes are called and compared, including callback record
  sizes; both null create/destroy slots are exercised.
- Get, try-get, and put provider-error paths, SDK code-OK callback errors, and
  exact get/try-get value-deleter counts are covered.
- The fatal destroy child asserts the fixture's actual destroy-call/message
  marker as well as a non-success exit. A non-null destroy result with
  converted code `OK` is converted, destroyed, and accepted; non-OK remains
  fatal.
- The forgotten-client child resolves a probe from the original module before
  loader drop and calls it after `mem::forget(client)` and loader drop. No
  second `LoadLibrary` inspector handle is used.
- The strong `Rc` lease and callback state remain retained through normal and
  forgotten-client lifetimes; the explicit lease close guard remains intact.

## Bounded recommendation

All technical P2 findings from the initial review are resolved. Keep the PJRT
client-create/destroy slice active behind the callback-factory policy gate
above. Once the user records the policy decision, the bounded client-create,
destroy, callback, and loader-lease subtree is suitable for completion review;
this does not complete plugin registry, backend, device, buffer, or other
later PJRT API subtrees.

## Verification

- `cargo test -p jaxlib --test pjrt_client_test -- --nocapture`: **11 passed**
  on Windows with the MinGW fixture compiler.
- `cargo clippy -p jaxlib --test pjrt_client_test -- -D warnings`:
  **passed**.
- `cargo fmt --all -- --check`: **passed**.
- `cargo test -p jaxlib --lib`: **1 passed**.
- `cargo test -p jaxlib --tests --no-run`: **passed**.

The pinned PJRT header revision is
`97b8433b3ed82b78b742f751d2c7f510e5d78d25`; JAX baseline is
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`. Direct source/header/fixture
inspection was used. No production, Cargo, graph, or index files were changed;
no Python execution was used.
