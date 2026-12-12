# Foundation frontier: concrete next dispatches

Status: dispatch contracts are prepared for bounded contract discovery. Queue
entries remain `needs-contract`; no task is marked ready or deactive by this
document. The connected upstream depgraph is the graph authority.

Baseline: JAX 0.12.1 (`jax-v0.12.1`, commit
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`). The observed connected graph is
`jax`, source `D:/work/projects/rust-jax/jax`, with 279,857 nodes and 478,850
edges, all active at the graph-info snapshot revision
`d32387024b864c148a0f9f0f949e966c8ee6321d3d9b0bbdcfe5895bc6c0da77`.
No graph mutation is authorized by these dispatches. The repository's current
Rust implementation and shared module wiring remain coordinator-owned.

## Dispatch rules

- Model: GPT-5.6 Luna, high reasoning, fresh context.
- A worker reads the exact upstream source and tests, then reports or writes
  only its owned target files after the contract is accepted. It does not edit
  Cargo manifests, `src/lib.rs`, `src/_src/mod.rs`, graph states, or another
  worker's files.
- The connected depgraph node IDs below are direct references. Their baseline
  state is `active`; the queue's `inventory_state` and migration status are
  coverage/dispatch bookkeeping and never replace graph authority.
- No dependency order is inferred. Each task records unresolved provider
  questions explicitly. A worker must stop at the contract boundary rather
  than inventing a shared type, ABI, warning facility, or filesystem lock.
- Existing translated files (`frozen_dict`, compilation-cache interface,
  monitoring, and path) are excluded from ownership. `lru_cache` may consume
  their published interfaces but must not edit them.

## Frontier A — deprecation state and warning behavior

Queue task: `task:jax/_src/deprecations.py` (currently `needs-contract`,
`inventory_state: active`).

Ownership:

- Source: `jax/jax/_src/deprecations.py` (lines 1–137).
- Rust target: `src/_src/deprecations.rs`.
- Focused test target: `tests/deprecation_test.rs`, translated from
  `jax/tests/deprecation_test.py`.
- Related source that must be inspected but not edited: `jax/jax/_src/internal_test_util/deprecation_module.py`,
  `jax/jax/__init__.py`, `jax/jax/core.py`, and the call sites found through
  the connected graph.

Graph evidence:

- File node: `file:jax/_src/deprecations.py` (`active`, source lines 1–137).
- Owned symbols: `DeprecationState`, `deprecation_getattr`,
  `accelerate_getattr_deprecation`, `is_accelerated_attribute`, `register`,
  `unregister`, `accelerate`, `is_accelerated`, and `warn`.
- The file node's persisted outgoing children are all active and local; no
  external dependency edge was used as an ordering claim.

Required provider decisions before implementation:

- Define the Rust representation of a module-level deprecated-attribute
  lookup. Python returns a callable `__getattr__`, warns, returns the stored
  object, or raises `AttributeError`; Rust cannot reproduce Python module
  mutation implicitly. The contract must name the explicit lookup API or
  macro and its ownership of deprecated values.
- Define warning delivery and escalation. `warn(id, message, stacklevel,
  error_class)` emits a deprecation warning while unaccelerated and raises the
  requested exception after acceleration. Do not silently print, panic, or
  collapse all exception classes.
- Define concurrent access requirements for the global registry. The source
  uses a process-global mutable dictionary; choose synchronization and error
  behavior from actual Rust callers, not a speculative general registry.

Named assertions:

- Translate module lookup `x` (returns 42 without a warning), `y` (returns 101
  with a deprecation warning), `z` (raises the source message), and unknown
  `w` (raises the module/name `AttributeError`).
- Register/accelerate/is-accelerated/unregister a unique ID; repeated use
  after unregister raises the exact source-shaped error.
- `warn` warns while unaccelerated and raises `ValueError` with the supplied
  message after acceleration. Preserve custom error-class behavior in the
  contract or record the precise supported limitation as active.

Dispatch mode: contract discovery first, followed by implementation only after
the warning, module-lookup, and synchronization decisions are accepted.

## Frontier B — persistent LRU cache

Queue task: `task:jax/_src/lru_cache.py` (currently `needs-contract`,
`inventory_state: active`).

Ownership:

- Source: `jax/jax/_src/lru_cache.py` (lines 1–217).
- Rust target: `src/_src/lru_cache.rs`.
- Focused test target: `tests/lru_cache_test.rs`, translated from
  `jax/tests/lru_cache_test.py`.
- Existing providers to consume read-only: `src/_src/compilation_cache_interface.rs`
  (`CacheInterface`) and `src/_src/path.rs` (`Path`/local dump-directory
  behavior). Do not edit either provider.
- Related consumer to inspect but not edit: `jax/jax/_src/compilation_cache.py`.

Graph evidence:

- File node: `file:jax/_src/lru_cache.py` (`active`, source lines 1–217).
- Direct persisted dependency child: `class:jax/_src/compilation_cache_interface.py#CacheInterface`.
- Local symbols include `LRUCache`, `_is_local_filesystem`, `_CACHE_SUFFIX`,
  `_ATIME_SUFFIX`, `filelock`, and `logger`; all are active in the baseline
  graph. The graph does not authorize assuming a Rust file-lock ABI.

Required provider decisions before implementation:

- Bind `LRUCache` to the existing `CacheInterface` exactly: `get(key)` returns
  an owned optional byte vector and `put(key, value)` propagates an error.
  Preserve empty-key rejection, duplicate-key no-op behavior, and empty values.
- Define local versus URI path behavior. The source accepts local paths and
  rejects non-local paths when `etils.epath` is unavailable. The current Rust
  path slice is local-only; keep cloud behavior explicitly active rather than
  pretending a URI is a local path.
- Define the lock provider for eviction-enabled mode (`max_size != -1`), its
  timeout/error mapping, and release-on-error behavior. Do not add a Cargo
  dependency or invent an ABI in this task; report the provider contract if it
  is not available.
- Preserve the on-disk format (`<key>-cache`, `<key>-atime`), nanosecond
  little-endian atime bytes, missing-atime-as-oldest behavior, size limit,
  deterministic heap tie-break by key, and no atime files when eviction is
  disabled.

Named assertions:

- Translate all `jax/tests/lru_cache_test.py` cases: missing/present keys,
  empty values and keys, eviction order, empty-value eviction, reopening an
  existing directory, missing atime, enabling eviction over an unbounded cache,
  oversized values warning/no-write, and no-atime mode.
- Add Rust assertions for `CacheInterface` method/error propagation without
  modifying the existing interface test. Use temporary directories and clean
  them up on both success and failure.

Dispatch mode: contract discovery plus local-cache implementation only if the
lock provider contract is already available. Otherwise return the exact lock
and error-provider blocker; leave the task `needs-contract`/active.

## Frontier C — environment report provider contract

Queue task: `task:jax/_src/environment_info.py` (currently `needs-contract`,
`inventory_state: active`).

Ownership:

- Source: `jax/jax/_src/environment_info.py` (lines 1–63).
- Rust target: `src/_src/environment_info.rs`.
- Focused test target: `tests/environment_info_test.rs`, derived from the
  `EnvironmentInfoTest.test_print_environment_info` case in
  `jax/tests/api_test.py`.
- Coordinator-only integration later: public export from `jax/jax/__init__.py`
  to the Rust crate's public API. The worker must report the exact wiring; it
  must not edit shared exports.

Graph evidence:

- File node: `file:jax/_src/environment_info.py` (`active`, source lines 1–63).
- Owned symbols: `try_nvidia_smi` and `print_environment_info`.
- The connected graph records the two local function children; imported
  provider details are verified from source below, not guessed from absent
  edges.

Required provider decisions before implementation:

- Version provider: Rust equivalents for `jax.__version__` and native
  `jaxlib` version string, with a Python-free source of truth.
- Device provider: exact Rust/native interface for first-device kind, total
  device count, local-device count, and process count. Define empty-device
  behavior rather than indexing an empty list blindly.
- Runtime metadata provider: Rust equivalents for the host OS/platform
  description, NumPy version replacement (or an explicit Rust dependency
  version contract), and filtered `JAX_`/`XLA_` environment variables.
- Optional `nvidia-smi` probe: invoke an executable directly with no shell or
  Python subprocess; map any failure to `None`, preserve successful stdout,
  and specify UTF-8 decoding behavior.
- Output contract: `return_string=true` returns the report without writing to
  stdout; false prints and returns unit/`None`. Preserve the source report
  labels and newline behavior, including device and process fields.

Named assertions:

- Run both `return_string=true` and `false`. The first emits no stdout; the
  second returns no value and emits the report.
- Assert the report contains the Rust/JAX version label, native version label,
  and numerical-runtime replacement label. Inject provider values in tests so
  tests do not require a particular host or GPU.
- Test missing and successful `nvidia-smi` probes and environment filtering;
  do not require NVIDIA hardware for the focused suite.

Dispatch mode: provider-contract discovery. No implementation may claim native
or version parity until the coordinator accepts these provider interfaces and
the selected platform/backend decision (Q-04).

## Handoff format

Each worker returns exact changed files, source symbols, provider decisions,
named checks with exit codes, unresolved behavior, and the connected depgraph
node IDs inspected. Workers do not mutate depgraph states. The coordinator
integrates shared exports and, only after independent review and focused checks,
records any scoped evidence; the full graph remains active until its own
authoritative completion gate passes.
