use std::collections::BTreeMap;

use jax::_src::core::ShapedArray;
use jax::_src::dtypes::DType;
use jax::_src::export::serialization::{
    ExportedEnvelope, MAX_SUPPORTED_CALLING_CONVENTION_VERSION,
};
use jax::_src::export::shape_poly::{DimExpr, symbolic_shape};
use num_bigint::BigInt;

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
fn exported_descriptor_validates_frontend_metadata_before_native_handoff() {
    let exported = jax::_src::export::_export::Exported {
        fun_name: "add".into(),
        in_tree: "(args, kwargs)".into(),
        in_avals: vec![ShapedArray::new(
            vec![BigInt::from(2)],
            DType::Float32,
            false,
        )],
        out_tree: "result".into(),
        out_avals: vec![],
        nr_devices: 1,
        platforms: vec!["cpu".into()],
        ordered_effects: vec![],
        unordered_effects: vec![],
        disabled_safety_checks: vec![],
        mlir_module_serialized: b"vhlo".to_vec(),
        calling_convention_version: MAX_SUPPORTED_CALLING_CONVENTION_VERSION,
        module_kept_var_idx: vec![0],
        uses_global_constants: false,
    };
    assert!(exported.validate().is_ok());
    assert_eq!(exported.mlir_module_serialized().unwrap(), b"vhlo");
    assert!(exported.mlir_module().is_err());

    let mut invalid = exported.clone();
    invalid.module_kept_var_idx = vec![1];
    assert!(invalid.validate().is_err());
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
    use jax::_src::export::serialization::{SERIALIZATION_VERSION, expired_error_msg};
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

    use jax::_src::export::shape_poly::{DimFactor, DimFactorOp};
    let mut env = BTreeMap::new();
    env.insert("a".to_owned(), 7);
    let f_div = DimFactor::from_operation(
        DimFactorOp::FloorDiv,
        vec![DimExpr::Var("a".to_owned()), DimExpr::Const(2)],
    );
    let f_mod = DimFactor::from_operation(
        DimFactorOp::Mod,
        vec![DimExpr::Var("a".to_owned()), DimExpr::Const(2)],
    );
    let f_max = DimFactor::from_operation(
        DimFactorOp::Max,
        vec![DimExpr::Var("a".to_owned()), DimExpr::Const(10)],
    );
    let f_min = DimFactor::from_operation(
        DimFactorOp::Min,
        vec![DimExpr::Var("a".to_owned()), DimExpr::Const(10)],
    );
    assert_eq!(f_div.to_string(), "floordiv(a, 2)");
    assert_eq!(f_div.evaluate(&env).unwrap(), 3);
    assert_eq!(f_mod.evaluate(&env).unwrap(), 1);
    assert_eq!(f_max.evaluate(&env).unwrap(), 10);
    assert_eq!(f_min.evaluate(&env).unwrap(), 7);
    assert!(f_div.get_vars().contains("a"));
    assert!(
        DimFactor::from_var("missing")
            .evaluate(&env)
            .unwrap_err()
            .to_string()
            .contains("not appearing in the shapes")
    );

    use jax::_src::export::shape_poly::DimTerm;
    env.insert("b".to_owned(), 3);
    let ta = DimTerm::from_var("a");
    let tb = DimTerm::from_var("b");
    let prod = ta.mul(&ta).mul(&tb);
    assert!(DimTerm::one().is_constant());
    assert_eq!(ta.to_var(), Some("a"));
    assert_eq!(prod.to_var(), None);
    assert_eq!(prod.to_string(), "a^2*b");
    assert_eq!(prod.evaluate(&env).unwrap(), 147);
    assert_eq!(prod.get_vars().len(), 2);

    use jax::_src::export::shape_poly::DimPoly;
    let pa = DimPoly::from_var("a");
    let pb = DimPoly::from_var("b");
    let p_sum = pa.add(&pb);
    let p_diff = pa.sub(&pb);
    let p_sq = p_sum.mul(&p_diff); // a^2 - b^2
    assert_eq!(p_sq.evaluate(&env).unwrap(), 49 - 9);
    assert_eq!(DimPoly::from_const(5).to_const(), Some(5));
    assert_eq!(pa.sub(&pa).to_const(), Some(0));
    assert_eq!(pa.to_const(), None);

    use jax::_src::export::shape_poly::{Comparator, SymbolicScope};
    let mut scope = SymbolicScope::new();
    scope.add_constraint(Comparator::Geq, pa.sub(&pb), "a >= b");
    scope.mark_initialized();
    assert!(scope.is_initialized());
    assert!(scope.check_constraints(&env).is_ok()); // 7 >= 3
    let mut bad_env = BTreeMap::new();
    bad_env.insert("a".to_owned(), 2);
    bad_env.insert("b".to_owned(), 5);
    assert!(
        scope
            .check_constraints(&bad_env)
            .unwrap_err()
            .to_string()
            .contains("a >= b")
    );

    use jax::_src::export::shape_poly_decision::{DecisionByElimination, ShapeDecision};
    let mut s2 = SymbolicScope::new();
    // a >= 4
    s2.add_constraint(Comparator::Geq, pa.sub(&DimPoly::from_const(4)), "a >= 4");
    // b == 3
    s2.add_constraint(Comparator::Eq, pb.sub(&DimPoly::from_const(3)), "b == 3");
    let dec = DecisionByElimination::build(&s2);
    assert_eq!(dec.term_bounds(&ta), (4.0, f64::INFINITY));
    assert_eq!(dec.term_bounds(&tb), (3.0, 3.0));
    assert_eq!(
        dec.is_geq(&pa.sub(&DimPoly::from_const(4))),
        ShapeDecision::True
    );
    assert_eq!(
        dec.is_geq(&pa.sub(&DimPoly::from_const(5))),
        ShapeDecision::Unknown
    );
    assert_eq!(
        dec.is_geq(&DimPoly::from_const(2).sub(&pb)),
        ShapeDecision::False
    );

    use jax::_src::export::_export::DisabledSafetyCheck;
    let p = DisabledSafetyCheck::platform();
    assert_eq!(p.to_string(), "platform");
    assert_eq!(p.is_custom_call(), None);
    let cc = DisabledSafetyCheck::custom_call("my_op");
    assert_eq!(cc.to_string(), "custom_call:my_op");
    assert_eq!(cc.is_custom_call(), Some("my_op"));
}

#[test]
fn generated_export_schema_and_compatibility_helpers_match_source() {
    use jax::_src::export::serialization::{get_platform_from_device_kind, validate_vjp_order};
    use jax::_src::export::serialization_generated::{
        AbstractValueKind, DTypeKind, EXPORTED_FIELDS, EXPORTED_FLATBUFFER_FILE_IDENTIFIER,
        RustTreeDefKind,
    };

    assert_eq!(EXPORTED_FLATBUFFER_FILE_IDENTIFIER, "JXEX");
    assert_eq!(RustTreeDefKind::Custom as u8, 5);
    assert_eq!(AbstractValueKind::AbstractToken as u8, 1);
    assert_eq!(DTypeKind::KeyUnsafeRbg as u8, 29);
    assert_eq!(EXPORTED_FIELDS.len(), 27);
    assert_eq!(EXPORTED_FIELDS[0], "serialization_version");
    assert_eq!(EXPORTED_FIELDS[26], "jax_version");

    assert_eq!(get_platform_from_device_kind("NVIDIA H100").unwrap(), "gpu");
    assert_eq!(get_platform_from_device_kind("cpu").unwrap(), "cpu");
    assert!(get_platform_from_device_kind("unknown").is_err());
    assert!(validate_vjp_order(0, false).is_ok());
    assert!(validate_vjp_order(1, true).is_ok());
    assert!(validate_vjp_order(1, false).is_err());
}
