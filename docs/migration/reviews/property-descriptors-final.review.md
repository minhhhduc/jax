# Final bounded property-descriptor review

Accepted source candidate: `cebe6a58ec31dfb440ee3a03f216d8fcf79c5c23`.
This coordinator review is independent of the production fixes and covers
the final source plus the earlier independent reviews of `c4aad14` and
`8d7b635`. No actionable finding remains in the declared read-only typed
property and original-callable-unwrapping slice.

Method lifetimes and method-level where predicates are retained on the typed
descriptor constructor. The getter body and ordinary attributes appear once;
aliases, private fields, borrowed returns and explicit lifetime bounds compile.
The descriptor stores the actual callable, does not invoke it on inspection,
and retains source-family declaration identity across generic instantiations.
Only an absent ordinary-property getter raises the blank AssertionError on
unwrap. The cached carrier retains its actual nonoptional callable; it adds
no cached-value runtime or invented missing-cached-getter assertion.

The earlier cfg finding was not reproduced. A separate minimal proc-macro
probe on the installed compiler establishes that cfg-disabled items are
removed and cfg_attr is expanded before the attribute macro runs, including
guards written after the proc-macro attribute. The redundant propagation code
was removed. Both guard orders and nested cfg_attr remain compile fixtures.
The probe is retained under primary `.gitnexus/cfg-review/`; it supersedes
the unverified macro-level cfg failure hypothesis in the earlier review.

The compiler harness now asks Cargo to build the current library and reads
its exact JSON artifact paths. It neither selects the first old rlib nor
assumes a target/debug layout. Twelve invalid cases each require their own
macro diagnostic; valid aliases/lifetimes/where bounds and custom target-dir
compilation pass. Unrelated missing-crate errors cannot satisfy those cases.

Coordinator checks on the frozen final candidate passed:

- property runtime: 9 tests;
- external compiler fixtures: 4 tests, including twelve independent rejected forms;
- Store: 20, PyArgs: 14, Trace: 7 tests;
- matching strict Clippy, workspace formatting and diff checks.

Primary logs are `.gitnexus/rust-jax/leader-property-final-review-{test,clippy}-20261213.log`.
The candidate worktree is source-clean. Primary integration and a new source-
frozen workspace/index gate are still required before any new graph closure.
Cached-value storage/invalidation, arbitrary Python descriptor lookup,
native use_cpp_class/use_cpp_method transport, and unsupported getter forms
remain active. Source-specific Store/EqualStore completion is assessed
separately; no whole-property-runtime claim follows from this review.
