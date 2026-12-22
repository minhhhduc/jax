use jaxlib::triton::{
    ReduceOp, ScanOp, TensorType, TritonDialectError, Value, register_dialect,
};

fn tensor(shape: &[usize], encoding: Option<&str>) -> Value {
    Value {
        ty: TensorType {
            shape: shape.to_vec(),
            element_type: "f32".into(),
            encoding: encoding.map(str::to_owned),
        },
    }
}

#[test]
fn dialect_registration_and_reduce_contract_match_source() {
    assert_eq!(register_dialect().namespace, "triton");
    let operands = [tensor(&[2, 4, 8], None), tensor(&[2, 4, 8], None)];
    let op = ReduceOp::new(&operands, -1).unwrap();
    assert_eq!(op.return_types[0].shape, vec![2, 4]);
    let scalar = ReduceOp::new(&[tensor(&[8], None)], 0).unwrap();
    assert!(scalar.return_types[0].shape.is_empty());
}

#[test]
fn reduce_encoding_failure_and_scan_identity_are_preserved() {
    let operand = tensor(&[2, 4], Some("blocked"));
    let error = ReduceOp::new_with_encoding_inference(&[operand.clone()], 1, |_, _| {
        Some("inferred".into())
    })
    .unwrap_err();
    assert_eq!(error, TritonDialectError::FailedReduceEncodingInference);
    let scan = ScanOp::new(&[operand], 0, true).unwrap();
    assert!(scan.reverse);
    assert_eq!(scan.return_types[0].shape, vec![2, 4]);
}

#[test]
fn invalid_axis_is_rejected_before_native_lowering() {
    let error = ReduceOp::new(&[tensor(&[2, 4], None)], 2).unwrap_err();
    assert!(matches!(error, TritonDialectError::AxisOutOfRange { .. }));
}
