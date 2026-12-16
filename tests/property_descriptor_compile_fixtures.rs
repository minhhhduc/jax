mod common;

use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use common::compile_fixtures::{build_library, compile_fixture};

#[test]
fn valid_property_fixture_compiles_as_a_real_external_crate() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let build = build_library(manifest_dir, None);
    compile_fixture(
        manifest_dir,
        &build,
        "property_descriptor_valid.rs",
        None,
        "property",
    );
}

#[test]
fn cfg_disabled_property_fixture_compiles_without_constructor() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let build = build_library(manifest_dir, None);
    compile_fixture(
        manifest_dir,
        &build,
        "property_descriptor_cfg.rs",
        None,
        "property",
    );
}

#[test]
fn invalid_property_fixtures_emit_their_own_macro_diagnostics() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let build = build_library(manifest_dir, None);
    let cases = [
        (
            "property_descriptor_cases/free_function.rs",
            "property requires",
        ),
        (
            "property_descriptor_cases/attribute_args.rs",
            "property does not accept arguments",
        ),
        (
            "property_descriptor_cases/by_value.rs",
            "property requires a shared",
        ),
        (
            "property_descriptor_cases/mutable.rs",
            "property requires a shared",
        ),
        (
            "property_descriptor_cases/typed_receiver.rs",
            "property requires a shared",
        ),
        (
            "property_descriptor_cases/extra_args.rs",
            "cannot have arguments after",
        ),
        (
            "property_descriptor_cases/unsafe.rs",
            "ordinary safe Rust method ABI",
        ),
        (
            "property_descriptor_cases/extern_abi.rs",
            "ordinary safe Rust method ABI",
        ),
        (
            "property_descriptor_cases/async.rs",
            "ordinary safe Rust method ABI",
        ),
        (
            "property_descriptor_cases/type_generic.rs",
            "may use lifetime parameters, but not method type or const parameters",
        ),
        (
            "property_descriptor_cases/const_generic.rs",
            "may use lifetime parameters, but not method type or const parameters",
        ),
        (
            "property_descriptor_cases/impl_trait.rs",
            "impl Trait` returns need a typed adapter",
        ),
    ];
    for (fixture, expected_diagnostic) in cases {
        compile_fixture(
            manifest_dir,
            &build,
            fixture,
            Some(expected_diagnostic),
            "property",
        );
    }
}

#[test]
fn valid_property_fixture_uses_a_custom_cargo_target_dir() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let target_dir = std::env::temp_dir().join(format!(
        "rust-jax-property-target-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock before epoch")
            .as_nanos()
    ));
    let build = build_library(manifest_dir, Some(&target_dir));
    compile_fixture(
        manifest_dir,
        &build,
        "property_descriptor_valid.rs",
        None,
        "property",
    );
    let _ = std::fs::remove_dir_all(target_dir);
}
