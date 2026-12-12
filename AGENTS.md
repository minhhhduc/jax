# Rust JAX agent guidance

Read [requirements](docs/requirements.md) and the relevant [architecture documents](docs/architectures/README.md) before changing implementation or design. Keep project documentation and skill instructions in English.

## Project-local skills

Skills are stored in `./.agent/skills/`. When a task matches, read the corresponding `SKILL.md` and only its relevant references. These skills supplement the project requirements and the user's current instructions.

| Task | Skill |
| --- | --- |
| Rust implementation, ownership, errors, performance, Cargo, and testing | [rust-best-practices](.agent/skills/rust-best-practices/SKILL.md) |
| Translate JAX Python, APIs/decorators, tests, examples, and tools | [port-jax-to-rust](.agent/skills/port-jax-to-rust/SKILL.md) |
| Connect Rust to C/C++, implement bindings/adapters, inspect unsafe boundaries | [integrate-jax-native](.agent/skills/integrate-jax-native/SKILL.md) |
| Review Rust changes or compare translations using GitNexus/depgraph | [review-rust-jax](.agent/skills/review-rust-jax/SKILL.md) |

Use the upstream graphs for translation reference. Use a separate GitNexus index for this repository's Rust code, excluding `/jax/`. Verify the connected store and index freshness; do not overwrite upstream graph data.

Source attribution and the installed external revision are recorded in [.agent/skills/sources.json](.agent/skills/sources.json). No skill grants permission to change global settings, publish, push, or expand the requested task.
