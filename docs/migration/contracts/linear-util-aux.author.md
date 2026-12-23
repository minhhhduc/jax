# `linear_util.merge_linear_aux` contract

This slice ports the pinned `jax._src.linear_util.merge_linear_aux` helper
from `jax/_src/linear_util.py:486-503`. It accepts two one-shot Rust callback
providers returning shared `Arc` values. The first callback is always evaluated
once. An outer concrete `StoreException` means the second callback must be
evaluated; every other error, including a wrapper whose source is a
`StoreException`, propagates immediately and the second callback is not called.

When exactly one callback succeeds, the result is `(true, value)` for the first
callback or `(false, value)` for the second, preserving the original `Arc`
identity. When both succeed, the helper returns `StoreException("both stores
occupied")`. When both classify as StoreException, it returns
`StoreException("neither store occupied")` with the source-equivalent
`from None` suppression while retaining the active implicit error context.

The shared Rust boundary returns provider failures as boxed `Error` values so
`SourceError` class, message, cause, and concrete identity remain available by
downcast. StoreException classification never compares display text or walks
an arbitrary source chain. The function-like macro is a single `$crate` forward
to this function, so function and macro forms share callback evaluation order
and ownership behavior.

`WrappedFun`, transformation caching, and all other `linear_util` source
callers remain active and are outside this bounded helper slice.
