//! Port of core cases from `jax/tests/jax_to_ir_test.py`.
use jax::_src::core::{
    CoreIrValue, Jaxpr, JaxprConstructionRuntime, JaxprEqnContextProvider, SourceError,
};
use jax::_src::effects::Effects;
use jax::tools::jax_to_ir::{
    has_jax_to_ir_export, jax_to_stablehlo, parse_ir_format, parse_shape_str,
    validate_input_constants, validate_output_destinations, IrFormat,
};

struct Ctx;
impl JaxprEqnContextProvider for Ctx {
    fn current_xla_metadata(&self) -> Result<Option<Vec<(String, CoreIrValue)>>, SourceError> {
        Ok(None)
    }
    fn jaxpr_eqn_ctx_values(&self) -> Result<Vec<CoreIrValue>, SourceError> {
        Ok(Vec::new())
    }
}
impl JaxprConstructionRuntime for Ctx {
    fn enable_checks(&self) -> bool {
        false
    }
}

#[test]
fn jax_to_ir_lowers_empty_jaxpr() {
    let jaxpr = Jaxpr::new_normal(&Ctx, vec![], vec![], vec![], vec![], Effects::new(), None, false, None)
        .unwrap();
    let ir = jax_to_stablehlo("empty_mod", &jaxpr).unwrap();
    assert!(ir.contains("empty_mod"));
}

#[test]
fn jax_to_ir_frontend_contracts_preserve_shapes_and_validation() {
    assert!(has_jax_to_ir_export("jax_to_hlo"));
    assert_eq!(parse_ir_format("HLO").unwrap(), IrFormat::Hlo);
    assert_eq!(parse_ir_format("TF").unwrap(), IrFormat::Tf);
    assert!(parse_ir_format("MLIR").is_err());

    for (text, dtype, shape) in [
        ("f32[]", "f32", vec![]),
        ("pred[1, 2]", "pred", vec![1, 2]),
        ("c128[4]", "c128", vec![4]),
    ] {
        let parsed = parse_shape_str(text).unwrap();
        assert_eq!(parsed.dtype, dtype);
        assert_eq!(parsed.shape, shape);
    }
    assert!(
        parse_shape_str("foo[]")
            .unwrap_err()
            .to_string()
            .contains("Invalid shape foo")
    );

    validate_input_constants(&["x", "y"], &["z"]).unwrap();
    assert!(validate_input_constants(&["x", "y"], &["y"]).is_err());
    assert!(validate_output_destinations(Some("ir.pb"), None).is_ok());
    assert!(validate_output_destinations(None, None).is_err());
}
