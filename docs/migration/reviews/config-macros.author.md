# Config function-like macro facade

Status: bounded implementation review artifact.

## Scope

This slice adds `jax::macros::_src::config::<function>!` forwards for the nine
currently included public free functions in `src/_src/config.rs`:

`parse_bool_value`, `bool_state_parser`, `enum_state_parser`,
`enum_state_parser_with_validator`, `bool_env`, `bool_env_from`,
`parse_enum_class`, `register_initial_states`, and `register_initial_states_from`.

The macros contain no parser, hook, storage, environment, or registration
logic. They call the canonical functions directly, so arguments and closures
are evaluated by the shared implementation exactly once in source order.
Provider and enum type arguments are explicit only where associated-type
inference cannot determine them (`P; value` and `P, E; value[, validator]`).

## Files

- `src/macros/_src/config.rs`: nine thin function-like macro forwards.
- `src/macros/_src.rs`: one `pub mod config;` facade export.
- `tests/config_macro_test.rs`: a compact provider fixture covering direct/bang
  result and error parity, generic type syntax, validator and lookup evaluation
  counts, registration order, and source-string enum diagnostics.
- `docs/migration/decorator-macro-map.md`: config-specific verified map rows.

No runtime config implementation, native provider, Cargo manifest, dependency,
graph/index state, or process environment was changed. Attribute forms and
general config context-manager macros remain unmapped and active.

## Verification

- `cargo test --test config_macro_test --quiet` — passed (4 tests).
- `cargo fmt --all` — passed.

The deterministic test provider is only a wrapper-sequencing fixture. It does
not claim native configuration ABI availability or Python-free native storage.
