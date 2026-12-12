# Config function-like macro facade review

Review date: 2026-12-11.

Scope: the nine function-like forwards in `src/macros/_src/config.rs`, the
`src/macros/_src.rs` facade, `tests/config_macro_test.rs`, the source-facing
functions in `src/_src/config.rs`, the canonical config rows in
`docs/migration/decorator-macro-map.md`, and the author handoff in
`docs/migration/reviews/config-macros.author.md`. This is a bounded forwarding
review, not a review of the complete config subsystem.

## Findings

No actionable forwarding defects found.

Each listed macro has exactly one corresponding public function and expands to
one `$crate::_src::config::...` call. The expansion preserves the function's
parameter order, return type, error type, and implementation path:

| Function | Macro | Generic syntax |
| --- | --- | --- |
| `parse_bool_value` | `parse_bool_value!` | inferred from `&T` |
| `bool_state_parser` | `bool_state_parser!` | `P; value` |
| `enum_state_parser` | `enum_state_parser!` | `P, E; value` |
| `enum_state_parser_with_validator` | `enum_state_parser_with_validator!` | `P, E; value, validator` |
| `bool_env` | `bool_env!` | inferred |
| `bool_env_from` | `bool_env_from!` | inferred |
| `parse_enum_class` | `parse_enum_class!` | inferred from `Result<E, _>` |
| `register_initial_states` | `register_initial_states!` | inferred from `&Config<P>` |
| `register_initial_states_from` | `register_initial_states_from!` | inferred from `&Config<P>` |

The explicit type prefixes are limited to the parser functions whose provider
and enum parameters cannot be recovered from an associated `P::Value` input.
The validator type is inferred as `_`; no type parameter is emitted as a
runtime expression. `$crate` keeps the forwards hygienic for external callers.

The five focused tests cover direct/bang result and error parity, validator
and environment lookup evaluation counts, registration order, and source
string enum diagnostics. The direct implementation remains the source of all
parsing, validation, environment, and registration behavior; the macros do
not add a generic decorator implementation or fake native provider.

## Active boundaries

These nine free-function forwards do not implement the required native config
provider or complete the config API. `Config<P>` still requires a provider,
and the generic `StateContextManager`, its attributes/class methods, and the
public config option catalog remain active translation/integration work. The
focused fixture therefore proves forwarding and sequencing only, not native
ABI, storage identity, thread-local behavior, JIT-cache integration, or
Python-free backend execution. The canonical map correctly marks broader
attribute/context-manager forms as unmapped.

## Verification

- `cargo test --test config_macro_test --quiet`: **5 passed**.
- `cargo clippy --test config_macro_test -- -D warnings`: **passed**.
- `cargo fmt --all -- --check`: blocked by pre-existing/unrelated formatting
  differences in `src/macros/_src/core.rs` and `tests/core_shape_test.rs`; no
  diff was made to those files.

The pinned upstream reference is JAX 0.12.1 at
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`. Source inspection and the focused
tests were used for this review. The available Rust index is stale relative to
the current Rust changes, so no graph claim is made and no index was refreshed
or modified. Upstream and project-local graph stores were left unchanged.
