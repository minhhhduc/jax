# Core Jaxpr parameter-order author evidence

Status: bounded `JaxprEqn.params` correction, 2026-12-12.

The pinned `jax/_src/core.py:411-463` stores the supplied parameter mapping
directly on each equation. Python dictionaries retain insertion order, and
`JaxprEqn.replace` reuses the original mapping when `params` is omitted while
retaining an explicitly supplied mapping object.

Rust now uses the canonical shared representation:

```text
type JaxprParams = Arc<RwLock<IndexMap<String, CoreIrValue>>>
```

`IntoJaxprParams` preserves existing constructor callers and identity rules:

- a `BTreeMap` is converted by its own iteration order into a fresh
  insertion-ordered map;
- an owned `IndexMap` moves into a fresh shared handle in its existing order;
- an existing `JaxprParams` handle is retained by `Arc` identity.

`JaxprEqnReplacement.params` accepts the canonical shared handle directly.
An omitted replacement field aliases the original equation map; an explicit
handle is stored exactly and remains externally mutable through the shared
lock. No generic mapping framework, nested-Jaxpr parameter traversal, native
runtime, or external NumPy dependency is introduced.

Focused tests cover non-alphabetic insertion order, BTreeMap compatibility,
shared constructor and replacement identity, external mutation visibility,
unchanged replacement aliasing, and the existing core/Jaxpr regression suites.
