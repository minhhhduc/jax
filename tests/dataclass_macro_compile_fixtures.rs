mod common;

use std::path::Path;

use common::compile_fixtures::{build_library, compile_fixture};

#[test]
fn valid_dataclass_fixtures_compile_as_external_crates() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let build = build_library(manifest_dir, None);
    compile_fixture(
        manifest_dir,
        &build,
        "dataclass_macro_valid.rs",
        None,
        "dataclass",
    );
    compile_fixture(
        manifest_dir,
        &build,
        "dataclass_macro_generic_preserve.rs",
        None,
        "dataclass",
    );
    compile_fixture(
        manifest_dir,
        &build,
        "dataclass_macro_generic_generated.rs",
        None,
        "dataclass",
    );
    compile_fixture(
        manifest_dir,
        &build,
        "dataclass_macro_generic_lifetime.rs",
        None,
        "dataclass",
    );
    compile_fixture(
        manifest_dir,
        &build,
        "dataclass_macro_order_preserve.rs",
        None,
        "dataclass",
    );
    compile_fixture(
        manifest_dir,
        &build,
        "dataclass_macro_init_false_default_before_required.rs",
        None,
        "dataclass",
    );
}

#[test]
fn invalid_dataclass_fixtures_emit_macro_diagnostics() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let build = build_library(manifest_dir, None);
    for (fixture, diagnostic) in [
        (
            "dataclass_macro_cases/frozen_public.rs",
            "frozen fields must be private",
        ),
        (
            "dataclass_macro_cases/bad_default.rs",
            "only boolean immutable defaults",
        ),
        (
            "dataclass_macro_cases/hash_derive.rs",
            "source-proven hash adapter",
        ),
        (
            "dataclass_macro_cases/duplicate_option.rs",
            "duplicate dataclass option",
        ),
        (
            "dataclass_macro_cases/default_order.rs",
            "required fields cannot follow defaulted fields",
        ),
        (
            "dataclass_macro_cases/explicit_derive_conflict.rs",
            "conflicts with explicit PartialEq/Eq derive",
        ),
        (
            "dataclass_macro_cases/init_false_missing_default.rs",
            "cannot initialize an init = false field without a default",
        ),
    ] {
        compile_fixture(manifest_dir, &build, fixture, Some(diagnostic), "dataclass");
    }
}
