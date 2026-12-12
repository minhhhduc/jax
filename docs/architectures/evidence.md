[Index](README.md) | [Requirements](../requirements.md)

# Evidence and limitations

- Active baseline: [JAX 0.12.1](https://github.com/jax-ml/jax/releases/tag/jax-v0.12.1), tag `jax-v0.12.1`, commit `f89b64d60e936e8612f15d8d5dd0c0003d5007fb`. The reference checkout is detached at this tag.
- GitNexus: repo `jax` contains 1,816 files, 65,337 nodes, 170,934 edges, 2,874 communities, and 990 selected flows. The index is stored in root `/.gitnexus/`; its recorded commit was checked against the release checkout. Results are stored at `../../.gitnexus/findings.jsonl` and `../../.gitnexus/flows.jsonl`, with baseline metadata in `../../.gitnexus/baseline.json`.
- Depgraph: the active graph is `jax-v0-12-1-interpreters`, containing 5,540 nodes and 7,393 edges across 7 parsed files. It covers only `jax/jax/_src/interpreters`. Results are stored at `../../.degraph/findings.jsonl`; `../../.degraph/baseline.json` records the release commit and graph file checksum.
- The previous depgraph snapshot `jax-interpreters` is historical and must not be used as evidence for release 0.12.1. Refreshing the baseline does not extend depgraph coverage to the whole repository.
- GitNexus retains a `main` index branch label from the previous snapshot even though the checkout is detached. Select the upstream repo explicitly and verify the recorded commit above rather than treating that label as the source baseline.
- GitNexus full-text/BM25 search is unavailable because the Windows FTS extension download returned HTTP 404. Symbol context, Cypher edge queries, and the lowering call trace were verified through the project-local MCP session.
- Static edges do not establish complete coverage of dynamic dispatch or Python/C++ boundaries. Node and flow counts are not measures of API translation progress.
- Rust implementation has started; current file coverage and executable checks are recorded in [translation progress](../migration/progress.md). No native FFI integration, native backend build, or performance benchmark has been validated. The native integration architecture still requires verification.
