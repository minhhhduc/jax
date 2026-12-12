# Ordered collections and fallible protocols review

Scope: the bounded ordered-collection slice in `src/_src/util.rs`, its
function-like forwards in `src/macros/_src/util.rs`, and the focused tests in
`tests/util_test.rs`. The source reference is JAX 0.12.1 at commit
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`, specifically
`jax/_src/util.py:617-649` (`stable_unique` and `OrderedSet`). This is a
bounded review; it does not complete the broader utility module or its
untranslated callers.

## Round-1 status

The implementation P2 described below and the follow-up focused assertion gap
are resolved by the second-probe fix and regression at
`src/_src/util.rs:789-807` and `tests/util_test.rs:1001-1002`. The independent
round-1 re-review is recorded in
`util-ordered-collections-fix-round1.review.md` and found no remaining
bounded findings.

## Findings

### P2 - `OrderedSetProtocol::add` omits the second equality/probe

Location: `src/_src/util.rs:767-775`.

The source `OrderedSet.add` first evaluates `elt not in self.elts_set`, then
calls `self.elts_set.add(elt)` as a separate operation, and only then appends
to `elts_list`. The second set operation performs another hash lookup and can
invoke the fallible equality callback again. The Rust implementation performs
the first full `probe_protocol` at line 768 and only a second
`elt.source_hash()` at line 773; it never performs the second equality/probe.

Trigger: insert an existing value with hash `h`, then insert a distinct
candidate with hash `h` whose `source_eq` returns `false` on the first call and
returns a `SourceError` on the second call. Python raises from `set.add` and
does not append the candidate. Rust returns `Ok(())`, appends it, and loses the
second callback's class/message/cause. The same omission lets `update` pass the
failure and continue instead of stopping at the failing item, so its partial
state and error ordering diverge.

Suggested fix: model the second `set.add` lookup as a second complete protocol
probe (or an equivalent helper), propagate its `SourceError` before mutating
the ordered storage, and add a stateful-callback regression covering second
equality failure. Keep the documented identity-before-equality rule for each
hash-matched probe and explicitly decide/document the pathological case where
the second probe's duplicate result differs from the first.

No other actionable findings were identified in this bounded slice. In
particular, `probe_protocol` hashes the candidate before scanning, compares
identity before equality only on hash matches, and `stable_unique_fallible`
eagerly consumes its input while retaining the first value. `?` propagation
returns the original `SourceError` object, preserving its class, message, and
cause. The static `Hash`/`Eq` adapters and explicit `Clone`/`Arc` ownership
adaptations are documented in the author contract rather than presented as a
dynamic Python-object implementation.

## Macro and evaluation review

`stable_unique!`, `stable_unique_fallible!`, and `stable_unique_protocol!` each
forward one expression through `$crate` to the shared implementation. The
three constructor forms are zero-argument forwards to the corresponding
shared constructors. There is no bare fallback or Python/native rewrite; the
focused macro test verifies one-time input evaluation. No option/default or
stacked-decorator behavior applies to these ordinary function helpers.

## Evidence and checks

- Upstream local GitNexus repository `jax`: pinned commit above, indexed
  2026-12-10, full retained source. Its `stable_unique` context reports the
  four `pxla.lower_sharding_computation` call sites; its `OrderedSet` context
  reports the source class and all six methods.
- Rust local GitNexus repository `rust-jax`: guarded refresh on 2026-12-12,
  243 files / 5,396 nodes / 8,991 edges, with no `jax/`-prefixed files and no
  import cycles. Targeted contexts resolve `probe_protocol` at lines 656-670
  and `stable_unique_fallible` at lines 626-640; the Rust index remains a
  structural aid, not behavioral proof. The connected MCP registry did not
  expose either project repository, so queries used the project-local
  `.gitnexus/query-mcp.mjs` wrapper. No graph or index data was mutated by this
  review.
- `cargo test --test util_test`: 31 passed.
- `cargo clippy --test util_test -- -D warnings`: passed.
- Scoped `rustfmt --edition 2024 --check` for `src/_src/util.rs`,
  `src/macros/_src/util.rs`, and `tests/util_test.rs`: passed.

The green focused checks do not cover a stateful equality callback that fails
on the second probe; that regression is the reason the P2 finding remains.
The broader utility callers, native/provider boundaries, and full translation
graph remain active.

## Bounded recommendation

Keep this ordered-collection/protocol subtree active until the second-probe
fix and its stateful equality/error-order test are reviewed. After that fix,
the bounded helper and macro slice can be reconsidered independently; this
artifact does not recommend deactivating the whole `util` module or its
callers.
