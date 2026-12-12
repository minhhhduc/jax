# `jax._src.linear_util.merge_linear_aux` auxiliary merge review

Review date: 2026-12-12.

Scope: commits `504d2f7c55ab5f7ba933f6ad03e4f39695509d1b` and
`359af79c2b8d409554e7a9eaded74ea34af8bc7a`, limited to
`merge_linear_aux`, its bang macro, the auxiliary error-context additions, and
the six focused tests. `WrappedFun`, transformation caching, and other
`linear_util` callers remain active.

## Findings

No remaining actionable findings in this bounded auxiliary merge slice.

The first callback is invoked exactly once. Its success always invokes the
second callback. Of first-callback errors, only a direct outer `StoreException`
(regardless of its message) is caught before invoking the second callback;
a wrapper whose `source()` is a `StoreException` is an unrelated
error, propagates as the same boxed value with its source chain, and does not
invoke the second callback. The same outer-type rule applies to the second
callback, including propagation of unrelated second errors.

Exactly one successful read returns the original `Arc` without cloning the
payload identity and reports the correct boolean. Two successful reads return
an unsuppressed `StoreException("both stores occupied")`. Two direct store
exceptions return `StoreException("neither store occupied")` with
`source() == None`/`from None` suppression while retaining the second
(`aux2`) store exception as implicit handler context; the first exception is
not incorrectly retained.

The fallible provider boundary preserves concrete error identity, class,
message, and cause. Classification does not compare display text or walk an
arbitrary source chain. The function-like macro is one hygienic `$crate`
forward, so function and macro forms share callback order, once-only
evaluation, and ownership behavior.

The source-defined Python subclass behavior is not claimed as a Rust runtime
feature: this adaptation classifies the outer concrete Rust `StoreException`
type, as documented in the author contract. No Python runtime was used.

## Bounded completion recommendation

The bounded `merge_linear_aux` function, its shared macro forward, and the
auxiliary `StoreHandlerContext::Implicit` representation are suitable for
completion/deactivation. This recommendation does not complete the remaining
`linear_util` transformation, `WrappedFun`, caching, or caller subtrees.

## Verification

- `cargo test --test linear_util_aux_test`: **6 passed**.
- `cargo test --test linear_util_test`: **16 passed**.
- `cargo clippy --test linear_util_aux_test -- -D warnings`: **passed**.
- `cargo clippy --test linear_util_test -- -D warnings`: **passed**.
- `cargo fmt --all -- --check`: **passed**.

The pinned source was read directly at
`jax/jax/_src/linear_util.py:486-503`; the author contract and prior Store/
debug-info reviews were also inspected. The primary Rust index metadata
available to the coordinator is current at commit
`540672dfa404ac03eba4d64125af3b598939084f` with 285 files and 6,193 nodes;
the auxiliary branch is not represented as a
separate indexed branch, so no branch-specific graph completeness claim is
made. No source, Cargo, graph, or index files were changed by this review.
