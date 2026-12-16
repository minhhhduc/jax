# Property descriptor fix round-1 review

Review target: `8d7b63531023d394214df0d18c249b6295445424` in the isolated
`property-descriptors` worktree. The original review is
`property-descriptors.review.md` at `31a6332`. This review is read-only with
respect to implementation, graph, and index state.

## Findings

### P2: `cfg`-like method attributes are not carried to the generated constructor

At `jax-macros/src/lib.rs:184-196`, the original `ImplItemFn` is emitted with
its attributes, but the generated `__jax_property_*` constructor is emitted
unconditionally. For example, an inherent method annotated with
`#[cfg(feature = "optional")]` disappears when the feature is disabled while
the generated constructor remains and still references `Self::method`; the
crate then fails to compile. The same issue applies to other conditional
attributes such as `cfg_attr` that remove the method. This violates the
contract's preservation of unrelated method attributes and is independent of
the repaired lifetime/`where` handling. Either propagate conditional
attributes to the generated constructor, or explicitly reject/narrow such
attributes and add a compile fixture proving the boundary. The pinned
Store/EqualStore methods do not currently use conditional attributes, so this
is a generic property-slice finding rather than a blocker specific to those
two roots.

### P2: compile-fail fixture proves only aggregate failure and uses a brittle
library discovery path

`tests/property_descriptor_compile_fixtures.rs:19-34,55-65` recursively picks
the first `libjax-*.rlib` below the hard-coded `target/debug/build` tree. It
does not bind the rlib to the current Cargo build, and it does not work with a
custom `CARGO_TARGET_DIR` or a release profile. The invalid fixture combines
the attribute-argument, free-function, receiver, extra-argument, unsafe,
async, method-type-generic, and `impl Trait` cases into one file, while the
harness checks only that rustc exits unsuccessfully. One intended diagnostic
or an unrelated external-library failure can therefore mask missing coverage.
Use the current target/profile/dependency path and isolate each rejected form
(or assert each expected diagnostic) so the fixture demonstrates the macro
diagnostics rather than merely any compilation failure. The default focused
run below passed, but this limits the strength and portability of the compile
evidence.

## Bounded behavior verified

The repaired expansion copies method lifetime generics and the method
`where` clause onto the generated descriptor constructor. The valid external
fixture exercises a type alias, a private field, an explicit receiver
lifetime, a borrowed return, an impl lifetime bound, and an unrelated method
attribute. The focused runtime test exercises nine cases, including generic
monomorphization identity, borrowed getter retention, delayed missing
ordinary-property assertion, Store/EqualStore annotations, cached
classification, and the forwarding bang macro.

The typed `_original_func` branches are source-shaped: direct functions,
ordinary properties, and cached properties return references to the retained
callable without invoking it. An absent ordinary `property.fget` yields the
blank `AssertionError` only on unwrapping. Cached callable storage is
non-optional, so the cached branch does not invent the ordinary-property
missing-getter assertion. `PropertyDescriptor::cached` enforces that
invariant; no cache runtime, `use_cpp_method`, native collector, or Python
descriptor lookup is claimed. Equality and hashing remain keyed by the
declaration identity, independent of callable value or kind.

The method-level generic fix preserves the original method body, receiver,
return tokens, visibility, and method attributes; no getter executes during
descriptor construction or inspection. `Store` and `EqualStore` retain their
existing typed method-call adaptation and behavior.

## Checks and scope

Passed in the candidate worktree:

- `cargo test --test property_descriptor_test --test property_descriptor_compile_fixtures --test linear_util_test --test util_pyargs_test --test core_trace_test` (9, 2, 20, 14, and 7 tests respectively);
- strict Clippy for those five targets (`-D warnings`); and
- `cargo fmt --all -- --check`.

A direct rustc invocation of the combined invalid fixture, using the built
candidate rlib and dependency search paths, emitted all nine intended macro
diagnostics (rather than an unrelated missing-library error). The test
harness nevertheless records only the aggregate nonzero status, so that
manual observation does not remove the fixture-quality finding above.

The candidate worktree was clean at the reviewed SHA. No production files,
Cargo manifests, graph states, or GitNexus indexes were changed by this
review. Cached-value runtime, native class/method collection, and root-owned
decorator-map updates remain explicit active frontiers. The two P2 findings
should be resolved or deliberately narrowed before treating the generic
property descriptor candidate as fully accepted; they do not by themselves
authorize Store/EqualStore graph closure.
