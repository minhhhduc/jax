# SourceMap function-like facade contract

This slice adds function-like macro forwards for the already implemented
`SourceMap` constructor, JSON deserializer, and JSON serializer. The shared
implementations remain `SourceMap::new`, `SourceMap::from_json`, and
`SourceMap::to_json`; the macros add no defaults, coercions, parser behavior,
or new error paths.

The source namespace exposes `jax::_src::sourcemap::SourceMap!`. The Rust-only
facade exposes the same constructor as
`jax::macros::_src::sourcemap::SourceMap!`, with class-named method forwards at
`jax::macros::_src::sourcemap::SourceMap::from_json!` and
`jax::macros::_src::sourcemap::SourceMap::to_json!`. Existing VLQ, segment, and
mapping macro forwards remain available from the new facade module.

Each expression argument is captured once in the shared forward. Constructor
inputs retain the existing `SourceSequence`/`Mappings` handles, and JSON
operations delegate directly to the existing live-value implementation. The
general Python `classmethod` descriptor, subclass binding, and factory
semantics remain active; this is only a bounded function-like API facade.
