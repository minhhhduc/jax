# Core shape and owned-dimension review

Status: independent review of the bounded CORE shape/memory slice. The review
compares the current Rust files with JAX 0.12.1 at
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`.

Reviewed files:

- `src/_src/core.rs`
- `src/_src/effects.rs` (only `DimensionOwner`, `OwnedDimensionValue`,
  `ShapeDim`, and the default shape-comparison path)
- `tests/core_shape_test.rs`
- `src/macros/_src/core.rs`
- `docs/migration/contracts/core-abstract-shape.md`
- `docs/migration/contracts/core-shape-owner.author.md`

Upstream source was checked directly in `jax/jax/_src/core.py` (shape helpers
at lines 2063-2117 and dimension predicates at 3184-3204), with the error
hierarchy in `jax/jax/_src/errors.py` (JAXTypeError is a TypeError subclass;
ConcretizationTypeError and TracerIntegerConversionError inherit it). The
upstream checkout is detached at the pinned revision. No source or graph state
was changed by this review.

## Findings

### P1 - TypeError raised by `is_dim` is not normalized into InvalidShape

- Rust: `src/_src/core.rs:624-641, 660-665, 708-729`.
- Source: `jax/jax/_src/core.py:2065-2091`.
- Trigger: a dimension whose first `operator.index` probe raises TypeError and
  whose subsequent `is_symbolic_dim`/`is_constant_dim` probe raises a
  TypeError, JAXTypeError, ConcretizationTypeError, or
  TracerIntegerConversionError.
- Impact: Python's outer `canonicalize_shape` catches that TypeError and raises
  the plain invalid-shape TypeError, retaining the caught exception as handler
  context. Rust maps `is_dim`'s `CoreError::Source(TypeError)` to
  `DimensionFailure::Core`, so `canonicalize_shape`/`canonicalize_dim` return
  the provider error directly and skip the canonical invalid-shape diagnostic.
  The `is_type_error()` classification already exists but is not used at this
  boundary.
- Suggested fix: when the `is_dim` probe fails with any source TypeError-class
  error, route it through the same `DimensionFailure::Type`/`invalid_shape`
  path as the initial index TypeError. Preserve non-TypeError failures as
  direct propagation.

The current 13-test target covers a non-TypeError initial failure and a
successful owner retry, but has no failing `is_dim` TypeError regression.

### P1 - `is_symbolic_dim` does not implement `getattr(..., None)` AttributeError fallback

- Rust: `src/_src/core.rs:646-665`; the behavior is codified by
  `tests/core_shape_test.rs:243-248`.
- Source: `jax/jax/_src/core.py:3184-3204`.
- Trigger: `dimension_as_value` is absent, or its property getter raises
  AttributeError. Python `getattr(value, "dimension_as_value", None)` returns
  the default in this case, so `is_symbolic_dim` is false and `is_dim` proceeds
  to the constant probe.
- Impact: the Rust protocol turns an AttributeError into `CoreError::Source`
  and stops `is_dim`. A normal non-symbolic dimension can therefore fail
  instead of being rejected by the later constant test or normalized by shape
  canonicalization. The focused test currently asserts this opposite behavior
  (`RaisingSymbolicProbe` must error), so it would preserve rather than detect
  the source mismatch.
- Suggested fix: represent an absent/AttributeError `dimension_as_value` probe
  as false at the symbolic predicate boundary, while still propagating other
  getter errors. Keep the later `operator.index` probe's broad swallowing
  behavior separate.

### P1 - Invalid-shape JIT hint lacks the source Tracer + ShapedArray guard

- Rust: `src/_src/core.rs:681-697`; `ShapeDimensionInput` only exposes
  `tracer_concrete_state() -> Result<Option<bool>, SourceError>` at lines
  217-236.
- Source: `jax/jax/_src/core.py:2104-2117`.
- Trigger: any provider that reports `Some(false)` but is not a `Tracer`, or is
  a tracer whose `typeof` result is not a `ShapedArray`.
- Impact: Rust appends the JIT `static_argnums` suggestion and origin messages
  for such values. Python requires all three conditions:
  `isinstance(x, Tracer)`, `isinstance(typeof(x), ShapedArray)`, and
  `not is_concrete(x)`. This produces incorrect diagnostics for symbolic or
  other provider-owned dimensions and can invoke origin hooks that the source
  would not inspect.
- Suggested fix: extend the provider contract with an explicit source-tracer
  marker and shaped-aval classification (or an equivalent single descriptor),
  and require both before adding the hint. Do not treat `Some(false)` alone as
  proof of the source type.

### P1 - Diagnostic `any(...)` does not short-circuit

- Rust: `src/_src/core.rs:681-687`.
- Source: `jax/jax/_src/core.py:2109-2113`.
- Trigger: a stateful shape provider with a non-concrete tracer followed by a
  dimension whose concrete-state probe has observable effects or fails.
- Impact: Python's `any(...)` stops at the first matching dimension. Rust keeps
  visiting every dimension after `nonconcrete_tracer` becomes true, and ignores
  all probe failures. This changes provider call counts, one-shot/generator
  state transitions, and whether later getter failures are observed. The
  source then performs a separate full origin-message pass only after the
  short-circuiting predicate succeeds.
- Suggested fix: give the diagnostic traversal an explicit successful-break
  mechanism (or a dedicated `any` protocol operation), preserving the first
  matching dimension and leaving the origin pass as a separate full traversal.

`OneShotShape` in the focused tests increments a visit counter but replays the
same item on every visit; it does not exercise a consumed iterator or the
short-circuit boundary.

### P2 - Origin lookup has no source `hasattr`/call error contract

- Rust: `src/_src/core.rs:692-697`, `ShapeDimensionInput::origin_msg` at
  lines 232-236.
- Source: `jax/jax/_src/core.py:2114-2115`.
- Trigger: a non-tracer dimension with an `origin_msg` provider, or a tracer
  whose `_origin_msg` lookup/call raises a non-AttributeError exception.
- Impact: Rust calls `origin_msg()` on every dimension once the hint is enabled
  and has no error channel; the source checks tracer type, uses `hasattr` to
  suppress AttributeError for an absent hook, and propagates other failures
  from the actual call. The Rust `Option<String>` protocol cannot preserve
  this distinction, and the current `let _ = ...` traversal silently ignores
  provider failures.
- Suggested fix: make origin lookup part of the typed tracer descriptor and
  return a source-aware result distinguishing absent/AttributeError from a
  real provider failure. Filter origin collection to the same tracer set used
  by the JIT hint.

### P2 - Error shape rendering differs from source `str(shape)`

- Rust: `src/_src/core.rs:322-332` and `748-762`.
- Source: `jax/jax/_src/core.py:2093-2102, 2104-2108`.
- Trigger: `canonicalize_dim` on an invalid dimension, for example
  `canonicalize_dim(&1.5_f64, "")`.
- Impact: source wraps the dimension as the one-element tuple `(1.5,)` and
  formats the whole shape with Python `str`; Rust renders `(1.5)` (no tuple
  comma) and relies on provider `source_repr`/Rust formatting. Simple vectors
  also differ for values such as booleans (`True` versus `true`) and quoted
  strings. This changes public TypeError text and weakens source-compatible
  diagnostics.
- Suggested fix: use a source-compatible shape formatter and render the
  one-element tuple with its trailing comma. Keep display-only formatting
  separate from owner equality/hash.

## Verified behavior and bounded non-findings

- `OwnedDimensionValue` retains the original `Arc<dyn DimensionOwner>`;
  equality/hash use class identity plus owner callbacks, while `source_repr`
  is display-only. `ptr_eq`, downcast, and equal-payload/different-class cases
  are covered by the focused tests.
- The stateful owner regression verifies the source retry sequence: initial
  TypeError, second successful probe returns the original owner, and
  recanonicalization invokes that same owner again and returns `BigInt(7)`.
- `ShapeDim::Symbolic(String)` remains an explicitly bounded legacy metadata
  arm; it is not used as a general symbolic-expression representation.
  `ShapeComparisonProvider` returns unavailable ordering for unknown symbolic
  pairs and does not invent lexical `Ord`.
- The source TypeError hierarchy is represented in `SourceErrorClass`, and
  non-TypeError failures from the initial index probe propagate. InvalidShape
  stores handler context without exposing it as `Error::source()`, matching the
  source's `raise` outside the `except` block.
- `MemorySpace` has Device/Host/Any; standard hashes are discriminant identity
  rather than display-name strings. Device/Host mappings, custom non-string
  kinds, and Any's typed assertion error are implemented. The tests do not yet
  exercise failing `has_memory_kind`/`memory_kind` getters or AttributeError
  suppression at that boundary.
- All seven function-like macro facades forward directly to the canonical core
  functions. Their expressions occur once in each expansion; no duplicate
  protocol implementation was found.
- No `AbstractValue`, `ShapedArray`, fake tracer/array, native SDK adapter, or
  interner rewrite was added in the reviewed files. The source
  `weak_value_interner`/`lib_weakref_lru_cache` behavior and array classes
  remain active future work as required by the contract.

## Verification and graph limits

Checks run without Python execution:

- `cargo test --test core_shape_test`: 13 passed, 0 failed.
- `cargo clippy --test core_shape_test -- -D warnings`: passed.

The upstream checkout is verified at the pinned commit. The connected GitNexus
registry has no `jax` or `rust-jax` repository; it only exposes unrelated
repositories, so no Rust caller/callee graph evidence was available. The
connected depgraph lists the canonical full-reference and full-working names,
but reports the same source `D:/work/projects/rust-jax`, revision
`1b023c38462339b73882e2563159e44a09e4212176c07bad04a3925a7fbb9e00`, and
285,534 active nodes / 355,147 active edges for both. This conflicts with the
project-local handoff's known 11-cache-node deactivation and is treated as a
store/freshness mismatch, not as progress evidence. No index or persisted
graph state was refreshed or mutated.

Verdict: **needs-fix** for the four P1 source-boundary findings. The owner,
comparison, memory, and macro portions are otherwise bounded and structurally
verified; AbstractValue/ShapedArray/native integration remain explicitly
unverified active scope.
