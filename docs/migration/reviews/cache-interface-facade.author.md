# Compilation-cache interface facade author report

Review date: 2026-12-11. This bounded change adds the canonical internal
function-like macro facade required by R-10/R-11:

- `jax::macros::_src::compilation_cache_interface::get!`
- `jax::macros::_src::compilation_cache_interface::put!`

Both macros are thin re-exports of the existing crate-root aliases, which
forward to the shared helpers in `src/_src/compilation_cache_interface.rs`.
The crate-root `jax::cache_get!` and `jax::cache_put!` aliases remain unchanged. No cache trait, ownership,
error, or runtime behavior was duplicated or changed.

The focused tests cover owned and borrowed cache expressions, typed get/put
errors, and exactly-once left-to-right evaluation of cache/key/value
expressions through the source-shaped facade. The facade module is registered
from `src/macros/_src.rs`.

The Rust cache interface and its consumers remain active in the working graph;
this report does not mutate graph state or deactivate consumers.
