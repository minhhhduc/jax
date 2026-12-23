//! Source-verified tests for `jax/_src/pallas/mosaic/error_handling.py`.

use jax::_src::pallas::mosaic::error_handling::{
    parse_location_string, redact_locations, VerificationError, MLIR_ERR_PREFIX,
};

#[test]
fn parse_and_redact_mosaic_locations() {
    let loc = r#"loc("add"(callsite("foo"("a.py":12:4) at callsite("bar"("b.py":30:8)))))"#;
    let (name, frames) = parse_location_string(loc).unwrap();
    assert_eq!(name, "add");
    assert_eq!(frames.len(), 2);
    assert_eq!(frames[0].func_name, "foo");
    assert_eq!(frames[0].filename, "a.py");
    assert_eq!(frames[0].lineno, 12);
    assert_eq!(frames[0].colno, 4);
    assert_eq!(frames[1].func_name, "bar");
    assert_eq!(frames[1].lineno, 30);

    let msg = format!("bad op\n{loc}\ntrailing");
    assert_eq!(redact_locations(&msg), "bad op\ntrailing");

    let err = VerificationError::new("mismatch");
    assert!(err.message.starts_with(MLIR_ERR_PREFIX));
    assert!(err.message.ends_with("mismatch"));
}

#[test]
fn runtime_errors_are_reformatted_and_redacted() {
    use jax::_src::pallas::mosaic::error_handling::{
        mlir_error_to_verification_error, mosaic_error_from_runtime_error,
        register_runtime_error_handler, verification_message,
    };

    let loc = r#"loc("add"(callsite("foo"("a.py":12:4))))"#;
    let message = format!("Mosaic failure\n{loc}\ntrailing");
    let error = mosaic_error_from_runtime_error(&message).unwrap().unwrap();
    assert_eq!(error.message, "Mosaic failure\ntrailing");

    // Non-Mosaic or location-less messages are skipped.
    assert!(mosaic_error_from_runtime_error("plain error").unwrap().is_none());
    assert!(mosaic_error_from_runtime_error("Mosaic without location")
        .unwrap()
        .is_none());

    assert_eq!(
        verification_message("top", &["first".to_owned(), "second".to_owned()]),
        "top\n first\n second"
    );
    let verification = mlir_error_to_verification_error("mismatch", &["note".to_owned()]);
    assert!(verification.message.ends_with("mismatch\n note"));

    assert!(register_runtime_error_handler()
        .to_string()
        .contains("register_xla_runtime_error_handler"));
}
