# PyTree native boundary contract

Status: source-verified boundary contract; implementation is intentionally
pending the backend decision below.

Baseline: JAX 0.12.1 (`jax-v0.12.1`), analyzed commit
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`. Evidence was read from the
upstream checkout under `jax/`. The native files remain unchanged.

## Public-to-native path

- `jax/jax/_src/lib/__init__.py:105,113` imports `jaxlib._jax.pytree` as
  `jax._src.lib.pytree`.
- `jax/jax/_src/tree_util.py:85-96` defines
  `tree_flatten(tree, is_leaf=None) -> (list[Any], PyTreeDef)` and
  `tree_unflatten(treedef, leaves) -> Any`; the first calls
  `default_registry.flatten`, and the second calls `treedef.unflatten`.
- `jax/jax/_src/tree.py:52-85,301-328` aliases these operations as
  `jax.tree.flatten` and `jax.tree.unflatten`.
- `register_pytree_node` (`tree_util.py:256-349`) passes a Python type and
  Python flatten/unflatten callbacks to each registry's `register_node`.
  `register_pytree_with_keys` (`:904-989`) creates a Python fallback callback
  when needed. `register_dataclass` (`:1041-1224`) creates Python callbacks
  and calls `register_dataclass_node`.

## Native signatures and ownership

`jax/jaxlib/pytree.h` declares:

- `PyTreeRegistry::Register(nanobind::object,
  nanobind::callable, nanobind::callable,
  optional<nanobind::callable>)` (`:99-108`).
- `RegisterDataclass(nanobind::object, vector<nanobind::str>,
  vector<nanobind::str>)` (`:105-108`).
- `FlattenOneLevel(nanobind::handle) -> nanobind::object` and its keyed
  counterpart (`:117-124`).
- Static `PyTreeDef::Flatten(nanobind::handle,
  nb_class_ptr<PyTreeRegistry>, optional<nanobind::callable>) ->
  pair<vector<nanobind::object>, nb_class_ptr<PyTreeDef>>` (`:227-232`).
- Instance flatten overloads accepting `nanobind::handle` and writing a
  vector, `absl::InlinedVector`, or `nanobind::list` (`:234-252`).
- `Unflatten(nanobind::iterable) -> nanobind::object` and a span overload
  (`:263-265`).

The returned leaves own nanobind/Python references (`pytree.h:234-236`).
`PyTreeDef` has either an unowned raw registry or an owning Python-heap
`nb_class_ptr` in `registry_ref_` (`:220-225,393-397`). Its nodes contain
`nanobind::object` metadata and dict keys (`:337-365`). `nb_class_ptr` itself
is a ref-counting pointer to a nanobind-wrapped class allocated on the Python
heap (`jax/jaxlib/nb_class_ptr.h:25-63`).

## Algorithm versus object access

The post-order traversal bookkeeping is C++ (`PyTreeDef::FlattenImpl`,
`pytree.cc:596-807`; `UnflattenImpl`, `:852-900`; `Compose`, `:1307-1324`;
`Tuple`/`Children`, `:1327-1371`). However, traversal and object access are
not separated:

- `FlattenImpl` calls Python leaf predicates, enters CPython recursion guards,
  reads tuple/list/dict elements, invokes custom Python callbacks, accesses
  attributes, and emits Python warnings (`:604-644,649-801`).
- Registry classification and custom registration use Python type identity,
  `nb::isinstance`, `nb::hasattr`, Python callables, and Python objects
  (`:101-200,215-241`). Dict ordering uses `PyDict_Size`, `PyDict_Next`, and
  `PyObject_RichCompareBool` (`:243-266`).
- Unflatten constructs Python tuples/lists/dicts/frozendicts, invokes custom
  callbacks, and calls dataclass types with Python kwargs
  (`:911-991`). `FlattenUpTo` and `Walk` likewise consume Python objects and
  callbacks (`:993-1215,1217-1268`).
- `BuildPytreeSubmodule(nanobind::module_&)` (`:1833-2145`) is a nanobind
  binding layer, not a Python-free API. `jax/jaxlib/jax.cc:316,749` creates
  `_jax` and calls it. No `extern "C"` entrypoint exists in `pytree.h/.cc`.

The protobuf path is structure-only: `pytree.proto:5-31` represents built-in
node kinds and string dict keys. `SerializeTo` rejects user-defined nodes and
uses nanobind string conversion (`pytree.cc:1595-1641`); `DeserializeFrom`
creates Python strings and a Python-heap `PyTreeDef` (`:1643-1697`). It cannot
flatten or unflatten Rust values.

## Build evidence

`jax/jaxlib/BUILD:1450-1480` defines `cc_library(name = "pytree")` from
`pytree.cc/.h`. Its direct dependencies include `:free_threading`,
`:hash_util`, `:nb_class_ptr`, `:pytree_cc_proto`, Abseil containers/hash/
strings/span, `@nanobind`, `@xla//third_party/python_runtime:headers`, and
`@xla//xla/pjrt:exceptions`; exceptions are enabled (`:1455-1458`).
The nanobind `_jax` extension (`BUILD:398-450`) and C++ consumers `jax_jit`,
`pjit`, and `py_mpmd_loaded_executable` depend on `:pytree`
(`:871-904,979-1025,1294-1320`).

## Capability result and pending decision

There is no existing Python-free entrypoint usable by Rust. A C ABI wrapper
around the current classes would still require `PyObject*`, nanobind
objects/callables, Python reference counting, and CPython callbacks.

Two bounded options remain:

1. **Backend-neutral C++ extraction.** Parameterize/extract the post-order
   traversal over a Rust-compatible value-access and node-data interface, then
   add a narrow C ABI adapter. This preserves traversal behavior but changes
   `pytree.cc/.h` to separate object access from traversal.
2. **Rust PyTree traversal.** Keep upstream C++ files untouched and implement
   equivalent Rust value/treedef traversal, preserving the observable order,
   arity, metadata, and registration semantics in the Rust contract.

If "preserve native implementations" means literal source/API preservation,
the requirements conflict for PyTree: existing C++ traversal cannot process
Rust-owned containers without CPython. The coordinator must record whether
backend-neutral extraction is allowed or equivalent traversal is authorized in
Rust. This decision is limited to the PyTree boundary; it does not authorize
rewriting numerical/native backends.

