# Core Jaxpr traversal fix round-1 review

Review target: commit `695b41e31cac4505ecd13add76edb082a2714637`
(`Use standard iterators for Jaxpr traversal providers`) in the
`core-traversal` candidate worktree. This re-review follows the previous
finding in `core-jaxpr-traversal.review.md` and compares the fix with the
authoritative traversal contract and pinned JAX 0.12.1 commit
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`.

## Acceptance

No actionable findings remain in this fix.

The previous provider-interface blocker is corrected. `src/_src/core.rs:906`
defines the public owned iterator alias as
`Box<dyn Iterator<Item = Result<CoreIrValue, SourceError>>>`, and
`JaxprTraversalProvider::values_iter` / `tuple_iter` use that exact standard
iterator shape. The bespoke `JaxprValuesIter` and `JaxprTupleItemsIter` traits
are gone. Both the typed map adapter and explicit `JaxprTuple` adapter now
implement the standard `Iterator` trait, and the new
`provider_accepts_standard_iterator_adapters` test uses `std::iter::once`
through the public provider
surface.

The shared cursor preserves the required behavior after the type correction:

- Provider factory, iterator-item, tuple-classification, and Jaxpr-
  classification errors retain class/message/cause, stop subsequent callbacks,
  and fuse the outer traversal.
- Values iterator creation remains deferred until first advancement. Typed
  map values are read under short locks, existing-key replacement stays live,
  and observed key insertion/deletion/reorder produces the source-shaped
  `RuntimeError`.
- A selected tuple iterator is consumed fully before the next mapping value or
  equation is requested; map/equation guards do not cross yields.
- `subjaxprs` reads the current equation index between parameter traversals,
  preserving append/removal behavior and equation/parameter order.
- `JaxprTuple` remains an explicit one-level tag. Nested tuples and plain
  `Vec` values are not recursively or implicitly classified; direct Jaxpr
handles preserve identity.
- Function and macro forms still forward once to the same implementation, and
  no provider/iterator `Send` or `Sync` bounds were added.

Recursive caller conversion, visited/deduplication policy, and complete public
re-exports remain active follow-up work outside this bounded helper slice.

## Verification

- `cargo fmt --all -- --check`: passed.
- `cargo test --test core_jaxpr_traversal_test`: 10 passed.
- `cargo clippy --test core_jaxpr_traversal_test -- -D warnings`: passed.
- Relevant regressions passed: `core_jaxpr_test` (15),
  `core_jaxpr_util_test` (12), and `core_ir_test` (11).
- Combined strict Clippy for those three regression targets passed.
- Public signature and caller search found only the typed implementation,
  focused provider tests, the `subjaxprs` delegation, and the two forwarding
  macros in the current Rust source; no existing caller was left with the
  removed wrapper-trait API.
- No Python was executed. No production, Cargo, graph, index, merge, commit,
  or push mutation was performed by this review; this file is the only change.

## Source and graph evidence

The pinned upstream source `jax/jax/_src/core.py:316-329` and local upstream
GitNexus context were rechecked. GitNexus reports the expected source symbols
and callers for `jaxprs_in_params` (316-321) and `subjaxprs` (324-329),
including core, dispatch, jaxpr-util, interpreter, Pallas, and test callers.
The query used explicit `repo: "jax"` with the project-local
`D:/work/projects/rust-jax/.gitnexus` store; upstream remains pinned at the
baseline revision (1,816 files, 65,337 nodes, 170,934 edges).

The separate Rust index remains at commit `4b7e574` (313 files, 6,640 nodes),
before candidate commit `695b41e`; the connected GitNexus service does not
expose the project repository. Accordingly, this re-review makes no current
Rust-index freshness or coverage claim and relies on direct source inspection
and the executable checks above.
