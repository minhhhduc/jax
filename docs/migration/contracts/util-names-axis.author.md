# `jax._src.util` callable names and named-axis contract

Status: bounded author contract for the callable-name and `maybe_named_axis`
slice. The remaining `util.py` inventory and downstream callers stay active.

## Source-verified scope

The pinned JAX 0.12.1 source (`jax/_src/util.py`) defines:

- `fun_name(fun, default_name="<unnamed function>")`: look up
  `__name__` with a `None` default; suppress only `AttributeError`; return any
  non-`None` value unchanged; otherwise recurse through `partial.func`, and
  otherwise return the caller's default.
- `fun_qual_name(fun)`: perform the same lookup for `__qualname__`, then recurse
  through `partial.func`, and finally call `fun_name(fun)` with its standard
  default.
- `maybe_named_axis(axis, if_pos, if_named)`: call `operator.index` once;
  dispatch `TypeError` to `if_named(axis)`, propagate every other indexing
  failure, and call `if_pos(pos)` for an exact successful index.

## Rust boundary

`CallableMetadataProvider` is the explicit fallible `getattr`/partial seam.
Metadata is returned as `CoreIrValue` (`Arc<dyn Any + Send + Sync>`) so a
non-string, false, empty, or otherwise arbitrary non-`None` value retains its
identity; this slice does not invent `Display`/string coercions or a Python
runtime. Provider `AttributeError` is the only suppressed getter class.
Provider errors and partial lookup failures retain their `SourceError` class,
message, and cause at the boundary.

`fun_name` and `fun_qual_name` return `Result<CoreIrValue, SourceError>` because
the Rust provider boundary is fallible. A partial recursive `fun_name` call
resets the caller's custom default to `"<unnamed function>"`, matching the
source's omitted argument. The helper performs no eager attribute or partial
lookups beyond the source order.

`maybe_named_axis` uses the existing fallible `IndexProtocol` and `BigInt`.
Only exact `SourceErrorClass::TypeError` selects the named callback; callback
errors are returned directly and are not interpreted as indexing failures.
The function-like macros are single forwards to these shared functions, so
each input expression is evaluated once.

## Deliberate limits

This contract does not claim a general Python callable object model, dynamic
`partial` construction, string conversion, or completion of the untranslated
utility callers. Callers requiring concrete string names must downcast or
otherwise interpret the returned `CoreIrValue` at their own typed boundary.
