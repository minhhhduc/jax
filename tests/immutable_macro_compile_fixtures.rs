mod common;

use std::path::Path;

use common::compile_fixtures::{build_library, compile_fixture};

#[test]
fn valid_immutable_fixture_compiles_as_an_external_crate() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let build = build_library(manifest_dir, None);
    compile_fixture(
        manifest_dir,
        &build,
        "immutable_macro_valid.rs",
        None,
        "immutable",
    );
}

#[test]
fn public_immutable_field_emits_the_source_fidelity_diagnostic() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let build = build_library(manifest_dir, None);
    compile_fixture(
        manifest_dir,
        &build,
        "immutable_macro_cases/public_field.rs",
        Some("immutable fields must be private"),
        "immutable",
    );
}
