mod common;

use std::path::Path;

use common::compile_fixtures::{build_library, compile_fixture};

#[test]
fn generic_rusttree_attribute_emits_concrete_type_diagnostic() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let build = build_library(manifest_dir, None);
    compile_fixture(
        manifest_dir,
        &build,
        "tree_util_registration_generic.rs",
        Some("require a concrete non-generic type"),
        "tree-util-registration",
    );
}

#[test]
fn invalid_dataclass_options_emit_string_list_diagnostic() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let build = build_library(manifest_dir, None);
    compile_fixture(
        manifest_dir,
        &build,
        "tree_util_registration_invalid.rs",
        Some("must contain only strings"),
        "tree-util-registration-invalid",
    );
}
