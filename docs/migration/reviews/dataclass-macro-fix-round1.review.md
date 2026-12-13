# Dataclass macro fix round-1 review

Candidate reviewed: `37cc94dbeb6b4fc9e3ff5da2debdd0d5aaea0b67` in
`D:\work\projects\rust-jax\.worktrees\dataclass-macro`; the worktree was
clean before and after verification. The upstream source checkout is clean at
the pinned JAX 0.12.1 commit
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`.

## Findings

No actionable findings in this bounded slice.

The previous generic-equality defect is fixed: generated `PartialEq` and `Eq`
impls preserve the item generics, lifetimes, and existing `where` predicates,
then add bounds for each declared field type. The external fixtures cover both
conditional `Generic<f64>` equality and a borrowed lifetime/where-clause
struct. Constructor impls do not inherit those equality bounds, so generated
`new`, `with_all`, plain immutable defaults, and factory calls are not
over-constrained.

The previous duplicate-implementation defect is fixed for visible derives:
`eq = derive` conflicts with explicit `PartialEq`/`Eq`, generated debug/source
repr conflicts with explicit `Debug`, and generated `Default` conflicts with
an explicit `Default` derive when all fields are defaulted. The individual
invalid fixture is compiled independently and checks the dataclass diagnostic.
The candidate also retains the resolved contract that `order = preserve`
emits no ordering implementation and is valid with `eq = none`; generated
ordering is not claimed by this bounded slice.

The implementation and tests preserve the required source-shaped behavior:

- declaration-order generated construction, exactly-once factory invocation,
  source `True`/`False` representation, and direct/root/source-facade
  constructor macro forwarding;
- private-field enforcement for `frozen`, with no public mutation escape;
- rejection of arbitrary defaults and `hash = derive`, avoiding the false
  claim that Rust `Vec` hashability represents Python list hashability;
- `init/eq/hash/repr/order = preserve` on `NameStack` and `GenericEffect`,
  including existing identity/value equality, hash, repr, and method bodies;
- unchanged `ErrorEffect` source ordering/equality/hash/repr implementation;
- hygienic `::core` generated paths, `$crate` constructor facades, and no
  runtime Python, erased registry, or native implementation changes.

The explicit-derive fixture places `dataclass` before `derive`, which is the
ordering where this attribute receives the derive metadata. A derive placed
before the dataclass attribute is removed by Rust's attribute expansion before
this proc macro can inspect it; the candidate documents that syntax limitation
and requires `eq/repr/init = preserve` for that case. This is not an
implementation regression in the reviewed fix.

## Verification

Focused tests passed:

- `cargo test --test dataclass_macro_test --test dataclass_macro_compile_fixtures --test property_descriptor_test --test property_descriptor_compile_fixtures --test deprecation_test --test source_info_util_test --test effects_test --test core_generic_effects_test`
  — all tests passed (including the custom-target property fixture and
  compiler-default-cfg-disabled fixture).
- `cargo test --test sourcemap_test` — 7 tests passed; the untouched SourceMap
  JSON/error behavior remains regression-safe.
- The same focused targets under `cargo clippy ... -- -D warnings` — passed.
- `cargo fmt --all -- --check` and `git diff --check` — passed.

The shared Cargo JSON fixture helper selected the current `jax` rlib and
dependency directories from compiler-artifact messages. Each invalid fixture
was compiled independently and checked for its own expected macro diagnostic,
without aggregate-failure masking. No C tests were needed for this macro-only
slice, so MinGW/`CC` configuration was not invoked.

The primary Rust GitNexus index is recorded at commit `d66756041a358e7bd46848e0f6c1df08b5c3ef4f`
with 395 files and 7,892 nodes; it predates this candidate worktree and was not
refreshed or used as candidate-completeness evidence. The canonical upstream
graphs and stores were not mutated. Source inspection was used for the
candidate-only macro changes and the pinned `deprecations.py`,
`source_info_util.py`, `core.py`, and `effects.py` contracts.

## Residual scope

This review does not close SourceMap private-field migration or exact source
repr/hash adapters, arbitrary defaults, generated ordering, dataclass
reflection (`fields`, `asdict`, `replace`), slots replacement identity,
`ClassVar`/`InitVar`/`kw_only`/`match_args`, runtime frozen-assignment errors,
or the ErrorEffect/SourceMap/native dynamic frontiers. Those remain active as
specified by the primary dataclass contract and were not falsely claimed by
this candidate.
