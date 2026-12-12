# Local dump-directory contract

Baseline: `jax/_src/path.py`, JAX 0.12.1 / `f89b64d60e936e8612f15d8d5dd0c0003d5007fb`.

## Ownership and interfaces

- Implementation: `src/_src/path.rs`; tests: `tests/path_test.rs`.
- Coordinator owns `src/_src/mod.rs` wiring. No Cargo dependency is needed.
- Public function: `make_jax_dump_dir(&str) -> std::io::Result<Option<Path>>`.
- Local representation: `Path = std::path::PathBuf`; `EPATH_INSTALLED = false`.
- Function-like macro: `jax::make_jax_dump_dir!(expression)`, forwarding once to the function.
- Shared injectable core: `make_jax_dump_dir_with_env<F>(&str, F) -> io::Result<Option<Path>>`, where `F: FnOnce(&str) -> Option<OsString>`. This is an environment-testing seam; the ordinary function reads the real process environment.

## Behavior and verification

| Input/condition | Required result | Named regression test |
| --- | --- | --- |
| Empty output | `Ok(None)`, no environment lookup | `empty_output_directory_returns_none_without_resolving_environment` |
| New nested local path | Recursive creation and `Ok(Some(path))` | `nested_output_directory_is_created_and_existing_directory_is_reused` |
| Existing directory | Success without changing its path | Same nested/existing test |
| File blocks a directory component | Propagated I/O error | `filesystem_creation_errors_are_returned` |
| `sponge`, missing/empty variable | `InvalidInput`; exact upstream error text | `sponge_requires_a_nonempty_undeclared_outputs_directory` |
| `sponge`, populated variable | Resolve only `TEST_UNDECLARED_OUTPUTS_DIR`, create directory | `sponge_uses_injected_output_directory_and_creates_it` |
| Macro expression | One evaluation and shared function behavior | `function_like_macro_shares_function_behavior_and_evaluates_input_once` |

Run `cargo test --test path_test` and `cargo clippy --test path_test -- -D warnings` after coordinator wiring. Initial integrated focused run: 7 tests passed. Independent review and Rust graph refresh are still required.

## Remaining scope

This contract covers local dump directories only. The upstream optional `etils.epath` cloud backend, complete PathProtocol/factory API and optional backend selection are not implemented. They remain active, and the whole file must not be deactivated. Rust uses `io::ErrorKind::InvalidInput` for the upstream `ValueError` condition. `var_os` retains OS strings; input path strings are Rust UTF-8 strings. Cloud-like strings currently reach local filesystem handling and do not acquire cloud semantics.
