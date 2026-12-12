# PyArgs fix-round review

Review target: frozen candidate
`ff34273de7dfb1a563bbb10a2e8e5ae6b64e8b9d`. The pinned source is JAX 0.12.1
at `f89b64d60e936e8612f15d8d5dd0c0003d5007fb`,
`jax/jax/_src/util.py:697-726`. This review rechecked the three P1 findings
from `util-pyargs.review.md` against the source contract and the candidate
code. The Rust index was stale for this candidate and was not refreshed or
used as behavioral evidence.

## Result

The three addressed operational defects are fixed in the bounded typed and
protocol paths:

1. Positional callback, mask-item, truthiness, and exhaustion
   `StopIteration` errors now use the exact PEP 479
   `RuntimeError("generator raised StopIteration")` wrapper and retain the
   original `SourceError` as its cause. Keyword-comprehension errors remain
   raw.
2. `PyArgsProtocol` stores ordered entries with the incoming source hash,
   source identity/equality, and last value. It does not recollect through
   Rust `Hash`/`Eq`, and existing source hashes are not recomputed.
3. `try_from_shared_providers` probes the tuple provider before the dict
   provider and retains the original `Arc` handles; `new` is clearly a
   separate owned typed convenience constructor.

No new P1 was found in these fixed paths. The source class/property and
arbitrary Python-object boundary remain active as documented below.

## Verification of the three fixes

### Positional PEP 479 behavior

`map_positional` and `map_positional_typed` call
`py_args_positional_error` at `src/_src/util.rs:1005-1023`. The same wrapper is
used for positional `map2` callbacks at `:1047-1052` and for positional mask
iterator/truthiness failures at `:1144-1150`, `:1183-1189`, and
`:1224-1229`. `py_args_positional_error` at `:1410-1420` wraps only
`StopIteration`, preserving all other error classes and the original error as
the cause. The keyword loops at `:1053-1058`, `:1154-1161`, `:1194-1200`,
and `:1233-1239` retain raw provider, exhaustion, and callback errors.

The new `positional_stopiteration_from_callbacks_and_masks_gets_pep479_cause`
test exercises map callback, map2 callback, mask-item error, truthiness error,
and keyword truthiness contrast. These cases would have returned the raw
error on the previous candidate. The existing short-`ys` test still verifies
the generated `StopIteration` cause, and source order remains args before
kwargs.

### Protocol output identity, caching, and ordering

`PyArgsProtocolEntry` at `src/_src/util.rs:747-753` stores `key`, `value`,
and one `source_hash`; `PyArgsProtocol` at `:755-799` owns a fresh ordered
vector under an `Arc<RwLock<_>>`. `insert_protocol_output` at `:1281-1303`
hashes only the incoming key, compares the cached hash, then uses
`Arc::ptr_eq` or `source_eq`. A match updates only the existing entry's
value, preserving the first key identity and the latest value. No
`IndexMap::collect`, Rust key hashing, or Rust equality is used when the
protocol result is assembled.

The protocol methods all use this same path: `map_with_dict_provider`
(`:965-984`), `map2_with_dict_provider` (`:1034-1060`),
`filter_with_mask_and_dict_provider` (`:1124-1163`),
`filter_with_mask_and_dict_provider_protocol` (`:1204-1241`), and
`map_protocol_with_dict_provider` (`:1252-1271`). Each invokes the callback
or truthiness operation before the corresponding insertion, so a failure
stops later callbacks/mask items. The typed ordinary path remains an
`IndexMap` path and is intentionally separate.

In addition to the focused tests, a temporary stdin Rust probe supplied two
distinct keys whose source relation was equal but whose Rust `Hash`/`Eq`
implementations deliberately panicked. The result retained the first key,
the second value, and exactly one source-hash call per key; it exited
successfully. A second probe observed the exact interleaving
`callback1, hash1, callback2, hash2`. These probes created no repository
files. The new focused protocol test also fails the former implementation's
source-hash expectation, while the probes verify the duplicate-key and
interleaving cases not covered by that test.

### Constructor order and identity handles

`try_from_shared_providers` at `src/_src/util.rs:907-920` evaluates the tuple
provider first, does not call the dict provider after a tuple error, and calls
`from_shared` only after both providers succeed. `args_kwargs` returns cloned
handles at `:922-925`, so `Arc::ptr_eq` holds for both original handles. The
new `validated_constructor_checks_tuple_before_dict_and_preserves_handles`
test verifies both order and identity. The owned `new` constructor at
`:879-899` remains explicitly separate and is not presented as an aliasing
source-object constructor.

This is a typed provider boundary: the providers return already-adapted
`PyArgsTuple`/`PyArgsDict` handles. The method itself cannot inspect an
arbitrary Rust value and perform Python's `isinstance(args, tuple)` or
`isinstance(kwargs, dict)` checks. Therefore arbitrary Python-object type
validation and the source `@property` macro remain active dynamic work; the
fix closes validation order and identity for the established Rust provider
seam, not the full object runtime.

## Other source-order checks

- `ys.into_iter()` is created before positional mapping in both typed and
  protocol `map2`; one value is consumed per argument, args precede keyword
  values, and leftovers remain unconsumed.
- Keyword provider acquisition follows all positional callback work in map,
  map2, and filter. Shared keyword iteration rechecks key identity/order and
  releases its read lock before callbacks, truthiness, source hashing, or
  equality. Live value replacement with stable keys remains observable.
- Typed outputs remain fresh `PyArgs` containers. Protocol outputs are fresh
  `PyArgsProtocol` containers with live ordered storage and no Rust
  hash/equality recollapse.
- The three bang macros still make one hygienic `$crate` forwarding call each;
  function and macro forms share the same implementation. No property or
  attribute macro has been added for `args_kwargs`; the source class/property
  mapping remains active.
- The fixed-size boolean-array adapter is exercised by the focused test's
  `&[true, true]` call and compiles as part of that test; no separate probe was
  necessary.

## Checks

The candidate worktree was clean before this review. Results:

- `cargo test --test util_pyargs_test`: 14 passed.
- `cargo test --test util_test`: 33 passed.
- `cargo test --test util_names_axis_test`: 7 passed.
- `cargo clippy --test util_pyargs_test --test util_test --test util_names_axis_test -- -D warnings`: passed.
- `cargo fmt --all -- --check`: passed.

The four new regression cases would not pass on the previous candidate:
the PEP 479 cases had raw errors, the constructor helper was absent, and the
protocol path did not cache source hashes or return protocol storage. No
production, test, Cargo, graph/index, Python, commit, or push changes were
made; this review added only this document.
