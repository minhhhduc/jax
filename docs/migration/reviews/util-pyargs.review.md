# PyArgs review

Review target: frozen candidate `4a3a76837484036f887355863fcd50e6b3566876`
(`8f27ff9` PyArgs implementation plus the fixed-size boolean-mask adapter).
The pinned source is JAX 0.12.1,
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`,
`jax/jax/_src/util.py:697-726`. The review used the source contract at
`docs/migration/contracts/util-pyargs.md`; the Rust index was known stale for
this candidate and was not refreshed or used as behavioral evidence.

## Findings

### P1 — positional `StopIteration` is not translated through PEP 479

The source tuple generator expressions in `map` (`util.py:718`) and the
`map2` callback path (`util.py:721-723`) turn a `StopIteration` escaping the
positional generator into `RuntimeError("generator raised StopIteration")`,
with the original exception as `__cause__`. The positional generator in
`filter_with_mask` (`util.py:709`) has the same rule for mask exhaustion,
mask-item errors, and truthiness errors. The keyword dict-comprehension phase
must continue to propagate the original `StopIteration`.

The candidate only wraps exhaustion of `ys` at `src/_src/util.rs:920` through
`py_args_positional_stop`; callback errors at `:921`, map callback errors at
`:883-887`, and positional mask/truthiness errors at `:984` and `:1021` are
returned unchanged. The positional mask exhaustion path calls `py_args_stop`
directly. A temporary source-derived Rust probe against this candidate
observed `StopIteration:inner` (no RuntimeError wrapper) for a positional
`map` callback, a positional `map2` callback, and a positional filter
truthiness callback; an empty positional mask iterator likewise returned bare
`StopIteration` with no cause. This is an exact class/message/cause mismatch,
not merely an untested edge case.

Suggested bounded fix: in the positional generator-equivalent loops, wrap
only a `SourceError` whose class is `StopIteration` with the exact
`RuntimeError` message and retain that error as the cause. Keep keyword-phase
provider, callback, and mask errors unchanged.

### P1 — dynamic protocol output rehashes existing keys and then falls back to Rust `Hash`/`Eq`

`insert_protocol_output` at `src/_src/util.rs:1086-1095` computes the incoming
source hash, then calls `existing.source_hash()` again for every existing
entry. A source dict insertion hashes the incoming key; it does not invoke a
fallible `__hash__` on every already-inserted key. A temporary probe with two
unique keys whose first key fails on its second `source_hash` call returned
`ProviderError("rehash")` on the second insertion. The source operation would
not make that call.

Both protocol paths then call `from_parts` (`:1032`/`:1066` and
`:1069-1074`), which rebuilds an `IndexMap` using Rust `Hash`/`Eq` after the
fallible source protocol has already run. This can deduplicate according to a
different relation, panic or otherwise fail outside `Result`, and move a
hash/equality failure after later callbacks and mask consumption. The plain
provider paths (`map_with_dict_provider` and
`filter_with_mask_and_dict_provider`) also send dynamic keys directly through
this infallible collection, so their output hash/equality failures are not
fallible source errors at all.

Suggested bounded fix: retain the incoming source hash beside each output
entry, compare stored hashes and identity/source equality without rehashing
existing entries, and provide a dynamic output representation/constructor
that does not recollect through Rust `Hash`/`Eq`. If the typed `IndexMap`
representation is retained, this dynamic source-protocol boundary must remain
explicitly incomplete rather than claiming arbitrary dict-subclass output
equivalence.

### P1 — the source constructor and constructor aliasing are not represented by `new`

The source constructor validates `isinstance(args, tuple)` and then
`isinstance(kwargs, dict)` before assignment (`util.py:698-702`), and stores
both original objects. `PyArgs::new` at `src/_src/util.rs:804-822` instead
accepts any `IntoIterator` for positional values, accepts only an owned
`IndexMap` for keywords, eagerly wraps/copies its elements, and cannot return
a source `AssertionError` for invalid input. `from_shared` (`:824-827`) does
preserve identity-bearing handles, but requires callers to have already built
the Rust-specific representation; it is not a constructor equivalent to the
source object-accepting `__init__`. The focused alias test only proves that
handles returned by a `new`-constructed object remain live; it cannot prove
aliasing to the original tuple/dict objects because `new` consumed and
converted them.

This is a source-surface gap distinct from the accepted typed `IndexMap`/Rust
iterator adaptation. A bounded completion needs either a documented dynamic
constructor/provider that performs the two assertions in order and preserves
the original aliases, or an explicit active status for the source constructor;
the current slice must not claim the constructor contract is complete.

## Verified behavior and bounded adaptations

- `SharedPyArgsItems` (`src/_src/util.rs:1159-1187`) captures key `Arc`
  identities, rechecks key count/order before each item, reads the live value,
  and releases the read guard before callbacks/protocols. Only `Arc` handles
  are cloned under the guard; user `Clone`, `Hash`, `Eq`, truthiness, and
  callbacks are not invoked while it is held. Value replacement with stable
  keys is observable on a later item. The returned tuple/map handles are live,
  and ordinary map/filter outputs are fresh.
- `map` performs positional callbacks before `items()` acquisition; `map2`
  constructs `ys.into_iter()` before callbacks, consumes one item per value in
  args-then-keyword order, and does not consume leftovers. Keyword-phase
  callback/provider errors remain unchanged. Mask length is checked before
  mask iteration or truthiness, and the mask is consumed in args-then-keyword
  order.
- Generic keys and insertion order are retained; the implementation is not
  string-only. The `PyArgsDictProvider` and `PyArgsMaskProvider` seams expose
  fallible length/items/iterator operations and are genuinely called. They
  remain an adapter boundary for arbitrary Python dict subclasses and
  arbitrary Python truthiness, rather than evidence that those objects are
  fully represented.
- The three exported bang macros in `src/macros/_src/util.rs:150-162` use one
  `$crate` forwarding call each. Their argument expressions are evaluated once
  and they share the function implementation. No property/attribute macro
  exists for the source `args_kwargs` property; the class/property mapping
  therefore remains active as the author note records.
- The fixed-size `[bool; N]` mask adapter compiles and runs in a temporary
  stdin Rust probe against the candidate; it selected one of two values from
  `[true, false]` and exited successfully. No production or test file was
  changed for that probe.
- Adding `SourceErrorClass::StopIteration` has no remaining exhaustive
  `SourceErrorClass` match in the inspected Rust callers; the focused tests
  compile and pass.

## Checks

The candidate worktree was clean before this review. Results:

- `cargo test --test util_pyargs_test`: 10 passed.
- `cargo test --test util_test`: 33 passed.
- `cargo test --test util_names_axis_test`: 7 passed.
- `cargo clippy --test util_pyargs_test --test util_test --test util_names_axis_test -- -D warnings`: passed.
- `cargo fmt --all -- --check`: passed.

The review added only this document. No graph/index refresh, source edit,
Cargo edit, Python execution, commit, or push was performed.
