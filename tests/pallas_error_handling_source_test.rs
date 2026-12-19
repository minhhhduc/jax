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
