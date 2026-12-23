use jax::_src::hijax_examples::{
    get_tuple_element, make_tuple, matmul_rank1, outer, quantize, tuple_type, QuantizedType,
};
use jax::docs::hijax_types::{notebook_contract, qarray_mapping_spec, qarray_partition, NOTEBOOK_EXPORTS};

#[test]
fn notebook_contract_covers_hijax_type_transforms() {
    let contract = notebook_contract();
    assert!(contract.custom_types && contract.lowering && contract.autodiff);
    assert!(contract.batching && contract.partitioning && contract.tuple_rusttree);
    assert!(NOTEBOOK_EXPORTS.contains(&"QArrayTy"));
    assert_eq!(qarray_partition("i").0, qarray_partition("i").1);
    assert_eq!(qarray_mapping_spec(), jax::_src::hijax::MappingSpec);
}

#[test]
fn qarray_contract_preserves_shape_lowering_and_roundtrip() {
    let quantized = quantize(&[0.0, 1.0, -2.0, 0.5], &[2, 2]).unwrap();
    assert_eq!(quantized.shape, vec![2, 2]);
    assert_eq!(quantized.scale.len(), 2);
    assert_eq!(QuantizedType::new(&[2, 2], vec![Some("X".into()), None]).unwrap().str_short(), "q8[2@X,2]");
    assert_eq!(QuantizedType::new(&[2, 2], vec![None, None]).unwrap().lowering_shapes(), (vec![2, 2], vec![2]));
    assert!((quantized.dequantize()[1] - 1.0).abs() < 0.02);
}

#[test]
fn rank1_contract_preserves_factor_shape_and_delegated_matmul() {
    let rank1 = outer(&[1.0, 2.0], &[3.0, 4.0]).unwrap();
    assert_eq!(rank1.shape(), (2, 2));
    assert_eq!(matmul_rank1(&[1.0, 1.0], (1, 2), &rank1).unwrap(), vec![9.0, 12.0]);
}

#[test]
fn typed_tuple_contract_preserves_static_component_access() {
    let tuple = make_tuple(["qarray", "scalar"]);
    assert_eq!(tuple_type(["QArrayTy", "f32"]).types.len(), 2);
    assert_eq!(get_tuple_element(&tuple, 1).unwrap(), "scalar");
    assert!(get_tuple_element(&tuple, 2).is_err());
}
