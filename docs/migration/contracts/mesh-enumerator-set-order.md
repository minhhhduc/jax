# Feasible mesh-assignment set-order contract

Status: research-only contract for the remaining
`_enumerate_feasible_logical_axis_assignments` slice. No Rust implementation,
test, Cargo, Git, graph, or index changes are made by this document. The
analysis uses pinned source and official CPython 3.12 source; it does not run
Python or use a Python oracle.

## Pinned source and active graph frontier

JAX is pinned to 0.12.1 revision
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`.
The enumerator is `jax/jax/_src/mesh_utils.py:498-563`:

1. Factor `logical_axis_size` with `_get_prime_factors`, accumulating
   multiplicities in an insertion-ordered `defaultdict`.
2. Compute `available_physical_mesh_shape` with the source NumPy array and
   row product.
3. Build `physical_axes_by_factor` by scanning physical axes in order and
   appending an axis once for every matching prime factor.
4. For each factor key in insertion order, evaluate
   `set(itertools.combinations(physical_axes_by_factor[factor], multiplicity))`.
5. Iterate `itertools.product(*assignments_by_factor)` lazily. Each yielded
   result starts as an int64 ones vector and multiplies the selected physical
   axes by the corresponding factor.

The upstream depgraph `jax` query was read-only. The enumerator node is active
at source lines 498-562 in graph revision
`3bfa904bd53894e2cb1e68165d1c78d5ff1e8a186e175106415d5f0a1e89a0e6`.
The subsequent edge query revision was
`9abd05231c1e469000d5394931773ae20b274b25f89d3e6479fcd924cf9d769a`; it
confirms active incoming edges from
`_create_device_mesh_for_nd_torus_splitting_axes` and
`SplitAxesDeviceMeshCreationTest.test_enumerate_feasible_axis_assignments`,
and an active outgoing edge to `_get_prime_factors`. The split caller,
preference helper, logical-mesh generator, and the direct test remain active.

The pinned direct tests at
`jax/tests/mesh_utils_test.py:808-848` require these ordered results:

| Physical shape | Existing assignment column | Logical size | Expected yielded vectors |
| --- | --- | ---: | --- |
| `[2, 2, 1]` | `[1, 2, 1]` | `4` | `[]` |
| `[12, 4, 4]` | `[2, 2, 1]` | `6` | `[6,1,1]`, `[3,2,1]`, `[3,1,2]` |
| `[4, 4, 8]` | `[2, 2, 2]` | `4` | `[2,2,1]`, `[2,1,2]`, `[1,2,2]`, `[1,1,4]` |

These are observable generator outputs, not merely a set of feasible values.

## Why insertion order and sorted order are both wrong

`itertools.combinations` itself emits position-based combinations in
lexicographic order of the input positions; the official Python 3.12
documentation states this and also states that elements are unique by position,
not by value. In this JAX helper the input list can contain repeated axis
numbers because an axis is appended once per matching prime factor. Therefore
the combination stream may contain equal value-tuples from different source
positions.

The surrounding `set(...)` removes equal tuples and exposes the remaining
tuples by CPython set-table slot order. It does not retain combination-stream
insertion order, and it is not equivalent to sorting the deduplicated tuples.
The direct expected lists above are evidence of this distinction. A Rust
`HashSet`, `BTreeSet`, insertion-ordered set, or sorted `Vec` must not be
selected as a silent substitute.

## CPython 3.12 evidence

The finite keys here are tuples of nonnegative Python ints (physical axis
indices). No string/bytes hash randomization participates, but the result is
still an implementation contract rather than a Python language guarantee.
The relevant official pinned sources are:

- [CPython v3.12.0 `Objects/setobject.c`](https://raw.githubusercontent.com/python/cpython/v3.12.0/Objects/setobject.c)
- [CPython v3.12.0 `Objects/tupleobject.c`](https://raw.githubusercontent.com/python/cpython/v3.12.0/Objects/tupleobject.c)
- [CPython v3.12.0 `Objects/longobject.c`](https://raw.githubusercontent.com/python/cpython/v3.12.0/Objects/longobject.c)
- [CPython v3.12.0 `Include/cpython/setobject.h`](https://raw.githubusercontent.com/python/cpython/v3.12.0/Include/cpython/setobject.h)
- [Python 3.12 `itertools.combinations`](https://docs.python.org/3.12/library/itertools.html#itertools.combinations)
- [Python 3.12 `sys.hash_info`](https://docs.python.org/3.12/library/sys.html#sys.hash_info)

The pinned C source establishes the following finite model.

### Integer and tuple hash

- For compact nonnegative `int` values, `long_hash` uses the integer value as
  the hash (the special `-1` remapping is irrelevant because axis indices are
  nonnegative). Very large Python ints use the documented modular long-hash
  path, but axis indices are bounded by `Py_ssize_t`/the input sequence.
- CPython 3.12's `tuplehash` uses the xxHash-derived accumulator. On a 64-bit
  build its constants are `XXPRIME_1 = 11400714785074694791`,
  `XXPRIME_2 = 14029467366897019727`, and
  `XXPRIME_5 = 2870177450012600261`, with rotate-left 31. For each element it
  adds `lane * XXPRIME_2`, rotates, and multiplies by `XXPRIME_1`; it then adds
  `len ^ (XXPRIME_5 ^ 3527539)`. A final all-ones result is remapped to
  `1546275796`.
- The tuple hash constants and rotate width have a 32-bit branch in the same
  source. `sys.hash_info.width` and `sys.maxsize` are therefore part of the
  compatibility target. The current project target is 64-bit, but portable
  32-bit parity is not implied by this contract.

### Set table, insertion, resize, and iteration

- A new CPython set starts with `PySet_MINSIZE = 8`; its table has
  `mask + 1` power-of-two slots. An active slot stores the tuple and cached
  `Py_hash_t`; empty and dummy slots have distinct markers.
- For an iterator input such as `itertools.combinations`, `set_update_internal`
  obtains the iterator and calls ordinary `set_add_entry` for each item. There
  is no dictionary-style length pre-sizing path for this iterable.
- Insertion starts at `i = hash & mask`, with `perturb = hash`. It checks the
  exact consecutive probe run controlled by `LINEAR_PROBES = 9` and then
  updates `perturb >>= 5` and `i = (i * 5 + 1 + perturb) & mask`. Arithmetic is
  unsigned/wrapping at the hash width.
- After a new slot, CPython resizes when
  `(fill * 5) >= (mask * 3)`. For these small sets the requested resize is
  `used * 4`, then the implementation chooses the smallest power-of-two table
  size strictly greater than that request. Rebuilds scan the old table by slot
  index and reinsert active entries with the same probe routine.
- Set iteration scans the final table from slot zero through `mask`, skipping
  empty and dummy slots. Thus the exposed order is final slot order, affected
  by tuple hash width, probing, load-triggered rehashes, and CPython version.

No insertion-order guarantee is claimed. The source C implementation is the
authority for the pinned compatibility target.

## Smallest faithful finite strategy

The smallest source-specific strategy is a bounded tuple/set compatibility
adapter, not a generic Python VM or generic Python set library:

1. Keep the source factor-key map insertion ordered and reproduce the source
   position-based `combinations` stream, including duplicate-valued tuples
   caused by repeated entries in `physical_axes_by_factor`.
2. For each factor group, insert each tuple into a private finite table using
   the pinned CPython 3.12 64-bit integer hash, tuple hash, equality, probe,
   and resize rules above. On an equal tuple, retain one active entry.
3. Enumerate active entries by final table slot order to obtain the exact
   `set(combinations(...))` order. Do not sort this output or restore source
   combination insertion order.
4. Feed those per-factor vectors to the source-ordered Cartesian product.
   Keep candidate materialization bounded to the finite combinations for one
   factor; the outer logical-axis generator remains lazy.

This adapter needs only axis-index tuples, `u64` wrapping arithmetic, a small
slot table, and equality over `Vec<usize>`/fixed tuples. It does not need
general Python object hashing, string hashing, mutation/deletion semantics,
or a dependency. If a future supported target includes 32-bit CPython parity,
the tuple constants, rotate, hash width, and table arithmetic require an
explicit second target; silently widening to 64-bit would change order.

## Laziness, errors, and split-caller relevance

The Python function is a generator. Calling it creates no candidates and does
not run its body; the first `next()` performs factorization, NumPy conversion,
row products, factor indexing, and per-factor set construction. Errors from
those phases therefore occur on first consumption. Once the per-factor sets
exist, `itertools.product` is lazy and each yielded vector is allocated as an
int64 ones vector only when consumed. An empty factor set produces no vector;
the caller later observes its own no-best-assignment behavior.

The split caller consumes candidates in order and updates the best candidate
only when `_prefer_first_logical_axis_assignment` returns true. The current
preference helper has a strict reverse-lexicographic final tie-break, so for
ordinary distinct candidates the final best value is order-independent even
though direct enumerator tests expose order. This does not license changing
the generator order: diagnostics, direct API behavior, laziness, and any future
non-total scoring function depend on it.

The enumerator's fixed-width arithmetic remains separate from public shape
products. `np.prod(assignment, axis=-1)` and each yielded `np.ones(...,
dtype=np.int64)` result use the approved ndarray/int64 boundary; Python factor
discovery remains arbitrary precision until the source assignment values are
written as int64.

## Decision and active remainder

Coordinator decision: the current Windows x86-64 batch uses the existing
project CPython 3.12 reference for tuple/set algorithms, 64-bit hash width and
table rules. This makes the compatibility target explicit; it does not add a
Python runtime. A generic Rust hash collection or sorted output is not faithful. No
additional product ambiguity exists for the current 64-bit target; 32-bit
cross-target parity is a separately unresolved compatibility boundary.

The feasible-enumerator root, split torus caller, preference/generator helper
roots, direct feasible-assignment test, and full torus/public/hybrid callers
remain active. This research document does not establish implementation,
successful testing, or graph-state closure.
