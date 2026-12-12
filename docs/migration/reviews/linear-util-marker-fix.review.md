# `linear_util` Store sentinel fix review

Review date: 2026-12-12.

Scope: commit `a68ed57ff36bca117e6e9d5d0356cc2a57e73571`, limited to the
canonical empty-store marker, `Store`/`EqualStore` insertion behavior,
established `CoreIrValue` dynamic handles, and related destruction/locking
regressions. The rest of `linear_util` remains outside this bounded review.

## Findings

No remaining actionable findings in the bounded sentinel fix.

The process-wide `empty_store_value()` marker remains identity-based. Storing
that exact marker leaves `Store` empty (`val()` still returns
`StoreException("Store empty")`, `is_occupied()` remains false, and a later
fresh insertion succeeds), while fresh `EmptyStoreValue` instances become
ordinary occupied values and subsequent writes are rejected. The same
delegation is preserved by `EqualStore`; its occupied equality/not-equality
behavior remains unchanged.

The accepted dynamic boundary recognizes both direct `EmptyStoreValue` and the
established `Arc<dyn Any + Send + Sync>` handle containing a direct canonical
marker. It does not recursively inspect arbitrary `Box`/`Arc` wrappers or
guess marker semantics. Reads and reset remain generic; only owned insertion
methods carry the documented `Any + 'static` boundary. Valid `None`, false,
zero, and empty-string values remain occupied values.

The store mutex is not held across user-visible destruction or callbacks:
replacement/reset moves the old value out before dropping it, current-value
handles are cloned before `EqualStore` comparison, and the marker branch's
owned input is dropped after the local mutex guard. This applies equally to
direct marker values and the dynamic `CoreIrValue` handle; the existing
reentrant `DropProbe` regression remains green. Canonical marker identity and
fresh-marker identity are preserved through `Arc` handles.

## Bounded recommendation and residuals

The canonical marker, `Store`, `EqualStore` delegation, and established
`CoreIrValue` insertion boundary are suitable for completion/deactivation.
This does not complete the remaining `linear_util` transformations,
`WrappedFun`, caching, or other caller subtrees. Python's dynamic subclass
runtime is not claimed; the Rust adaptation intentionally supports the
documented concrete representations only.

## Verification

- `cargo test --test linear_util_test`: **19 passed**.
- `cargo test --test deprecation_test`: **17 passed**.
- `cargo clippy --test linear_util_test -- -D warnings`: **passed**.
- `cargo clippy --test deprecation_test -- -D warnings`: **passed**.
- `cargo fmt --all -- --check`: **passed**.

The pinned source was read directly at
`jax/jax/_src/linear_util.py:89-142`; the root sentinel review and author
contract were inspected. The primary Rust index was stale after newer
auxiliary integration, so no current graph-backed caller/completeness claim
is made. No implementation, Cargo, graph, index, or Python files were changed
by this review.
