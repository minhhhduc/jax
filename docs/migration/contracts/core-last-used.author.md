# Core `last_used` author evidence

Status: bounded core utility slice, 2026-12-12.

The pinned `jax/_src/core.py:4434-4442` implementation is translated by
`src/_src/core.rs::last_used`:

1. Seed an insertion-ordered map from non-literal Jaxpr output variables in
   output order, with `None` values.
2. Traverse equations in reverse order.
3. Traverse each equation's input atoms in forward order.
4. Insert a non-literal `Var` only when absent, retaining the first insertion
   position and the equation that performed its last read.

`IndexMap<Var, Option<JaxprEqn>>` is used directly. Literals are ignored,
unused inputs are absent, duplicate output variables retain one seed position,
and an output variable's seeded `None` is never replaced by an equation use.
`clean_up_dead_vars` is intentionally not included because its key-error and
drop-order contract remains outside this task.

`JaxprEqn` now carries a private `Arc<()>` identity token. Construction and
`replace` create fresh equation identities, while `Clone` aliases the token;
field handles and replacement sharing remain unchanged. `is_same` is the
source `is` identity check used by `last_used` consumers.

The function-like macro
`jax::macros::_src::core::last_used!` forwards directly to the canonical
function and evaluates its expression once. No native/JIT/NumPy behavior or
Python runtime is introduced.
