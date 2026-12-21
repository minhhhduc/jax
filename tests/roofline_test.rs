//! Port of core cases from `jax/tests/roofline_test.py`.
use std::collections::BTreeMap;
use std::sync::Arc;

use jax::_src::core::{Primitive, ShapedArray};
use jax::_src::dtypes::DType;
use jax::experimental::roofline::{
    RooflineResult, RooflineRule, RooflineRuleContext, RooflineShape, dtype_bytes, lookup_roofline,
    register_roofline, register_standard_roofline,
};
use num_bigint::BigInt;

#[test]
fn roofline_arithmetic_intensity() {
    let r = RooflineResult {
        flops: 200,
        unshared_hbm_bytes: 50,
        ..Default::default()
    };
    assert!((r.arithmetic_intensity() - 4.0).abs() < 1e-12);
    assert_eq!(RooflineResult::default().arithmetic_intensity(), 0.0);
}

#[test]
fn roofline_contract_registers_and_combines_metadata() {
    let aval = ShapedArray::new(
        vec![BigInt::from(2), BigInt::from(3)],
        DType::Float32,
        false,
    );
    let shape = RooflineShape::from_aval(&aval).unwrap();
    assert_eq!(shape.size(), 6);
    assert_eq!(shape.bytes(), 24);
    assert_eq!(RooflineShape::total_bytes(&[aval.clone()]).unwrap(), 24);
    assert_eq!(dtype_bytes(DType::Float32).unwrap(), 4);

    let primitive = Primitive::new("roofline_test_primitive");
    let rule: RooflineRule = Arc::new(|_, shapes, _| RooflineResult {
        flops: shapes[0].size() as u64,
        hbm_bytes: shapes[0].bytes() as u64,
        ..Default::default()
    });
    let returned = register_roofline(&primitive, Arc::clone(&rule));
    assert!(Arc::ptr_eq(&returned, &rule));

    let context = RooflineRuleContext {
        name_stack: "roofline_test".into(),
        primitive: primitive.clone(),
        avals_in: vec![aval.clone()],
        avals_out: vec![aval],
        jaxpr_eqn_ctx: None,
        mesh: None,
        pin_lhs_in_vmem: false,
        pin_rhs_in_vmem: false,
    };
    let result = lookup_roofline(&primitive).unwrap()(&context, &[shape], &BTreeMap::new());
    assert_eq!(result.flops, 6);
    assert_eq!(result.hbm_bytes, 24);

    register_standard_roofline(&primitive);
    assert_eq!(
        lookup_roofline(&primitive).unwrap()(&context, &[], &BTreeMap::new()),
        RooflineResult::zeros()
    );
}
