use std::collections::BTreeMap;

use jax::_src::export::serialization::{
    ExportedEnvelope, MAX_SUPPORTED_CALLING_CONVENTION_VERSION,
};
use jax::_src::export::shape_poly::{DimExpr, symbolic_shape};

#[test]
fn export_envelope_round_trip_and_version_check() {
    let env = ExportedEnvelope {
        version: MAX_SUPPORTED_CALLING_CONVENTION_VERSION,
        function_name: "add_fn".to_owned(),
        mlir_module: b"module @add_fn {}".to_vec(),
    };
    let bytes = env.serialize().unwrap();
    let back = ExportedEnvelope::deserialize(&bytes).unwrap();
    assert_eq!(back, env);

    let bad = ExportedEnvelope {
        version: 1,
        function_name: "bad".to_owned(),
        mlir_module: vec![],
    };
    assert!(bad.serialize().is_err());
    assert!(ExportedEnvelope::deserialize(b"NOPE").is_err());
}

#[test]
fn symbolic_shape_parses_and_evaluates() {
    let dims = symbolic_shape("b, _, 4").unwrap();
    assert_eq!(
        dims,
        vec![
            DimExpr::Var("b".to_owned()),
            DimExpr::Var("_dim1".to_owned()),
            DimExpr::Const(4),
        ]
    );
    let mut bindings = BTreeMap::new();
    bindings.insert("b".to_owned(), 8);
    bindings.insert("_dim1".to_owned(), 16);
    assert_eq!(dims[0].evaluate(&bindings).unwrap(), 8);
    assert_eq!(dims[1].evaluate(&bindings).unwrap(), 16);
    assert_eq!(dims[2].evaluate(&bindings).unwrap(), 4);
    assert!(symbolic_shape("a + b").is_err());
}

#[test]
fn export_serialization_version_and_decision_helpers() {
    use jax::_src::export::serialization::{expired_error_msg, SERIALIZATION_VERSION};
    use jax::_src::export::shape_poly_decision::{bounds_decision_const, sgn};

    assert_eq!(SERIALIZATION_VERSION, 13);
    let msg = expired_error_msg(5, Some("0.8.0"));
    assert!(msg.contains("serialization version 5."));
    assert!(msg.contains("created with JAX version 0.8.0."));
    assert!(!expired_error_msg(5, None).contains("created with JAX version"));

    assert_eq!(sgn(0.0), 1);
    assert_eq!(sgn(3.0), 1);
    assert_eq!(sgn(-1.0), -1);
    assert_eq!(bounds_decision_const(4.0), (4.0, 4.0));
}
