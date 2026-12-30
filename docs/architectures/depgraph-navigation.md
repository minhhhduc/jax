[Index](README.md) | [Requirements](../requirements.md)

# Optional upstream dependency lookup

Depgraph is optional for read-only upstream dependency lookup. Preserve all graph states. GitHub issues and linked PRs track current work. The initial translation inventory is complete. Historical flags may reflect investigations. They neither certify parity nor determine issue status, merge readiness or project completion.

Use GitNexus first. If additional upstream dependency context is useful, select only `jax-v0-12-1-full-working-20261211` with `DEPGRAPH_HOME=D:\work\projects\rust-jax\.degraph`. Verify the store and pinned release. Run queries sequentially, resolve exact IDs through `get_node_tree` before `get_node`, and omit `expected_revision` when switching query types. Leave the reference store untouched.

## File-scoped subagent dispatch

Assign each worker an exact source file and Rust target, expected behavior/tests, node IDs when available, and ownership of specific output files. Give it only necessary dependency signatures and shared decisions. It can query GitNexus for additional callers/callees or contracts when needed; file-scoped context does not authorize guessing cross-file interfaces.

The coordinator owns integration, review and GitHub tracking. Workers report implemented behavior, checks and unresolved gaps. Parallel workers must preserve changes made by others.
