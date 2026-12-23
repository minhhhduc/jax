//! Source-verified tests for `jax/_src/pallas/utils.py` and `einshape.py`.

use std::collections::BTreeMap;

use jax::_src::pallas::einshape::{
    get_einshape_dims, parse_equation, parse_side, MergeDims, SplitDims, Transpose,
};
use jax::_src::pallas::utils::{
    align_to, cdiv_signed, erf_inv_32_lowering_helper, erf_inv_64_lowering_helper,
    next_power_of_2_checked, nextafter_f32_lowering, nextafter_f64_lowering, sign_lowering_f64,
    strides_from_shape, MeshInfo,
};

#[test]
fn pallas_utils_match_upstream_semantics() {
    assert_eq!(cdiv_signed(8, 2).unwrap(), 4);
    assert_eq!(cdiv_signed(9, 2).unwrap(), 5);
    assert!(cdiv_signed(8, 0).is_err());
    assert_eq!(align_to(8, 4).unwrap(), 8);
    assert_eq!(align_to(5, 4).unwrap(), 8);
    assert_eq!(strides_from_shape(&[2, 3, 4]), vec![12, 4, 1]);
    assert_eq!(next_power_of_2_checked(0).unwrap(), 1);
    assert_eq!(next_power_of_2_checked(5).unwrap(), 8);
    assert!(
        next_power_of_2_checked(-1)
            .unwrap_err()
            .to_string()
            .contains("non-negative integer")
    );
    let error = next_power_of_2_checked((1_i64 << 62) + 1).unwrap_err();
    assert!(matches!(
        error,
        jax::_src::core::CoreIrError::Source(ref source)
            if source.class() == jax::_src::core::SourceErrorClass::OverflowError
    ));
    assert!(erf_inv_32_lowering_helper(0.0).abs() < 1e-7);
    assert_eq!(erf_inv_32_lowering_helper(1.0), f32::INFINITY);
    assert!(erf_inv_64_lowering_helper(0.0).abs() < 1e-12);
    assert_eq!(erf_inv_64_lowering_helper(-1.0), f64::NEG_INFINITY);
    assert!(sign_lowering_f64(f64::NAN).is_nan());
    assert_eq!(sign_lowering_f64(-3.0), -1.0);
    assert_eq!(sign_lowering_f64(0.0), 0.0);
    assert_eq!(sign_lowering_f64(3.0), 1.0);

    assert!(nextafter_f32_lowering(0.0, 1.0) > 0.0);
    assert_eq!(nextafter_f64_lowering(1.0, 1.0), 1.0);
    assert!(nextafter_f64_lowering(f64::NAN, 1.0).is_nan());

    let info = MeshInfo::from_shape_and_names(vec![2, 4], vec!["x".to_owned(), "y".to_owned()]);
    assert_eq!(info.mesh_strides, vec![4, 1]);
}

#[test]
fn pallas_einshape_parser_and_transforms() {
    assert_eq!(
        parse_side("a(bc)d").unwrap(),
        vec![vec!['a'], vec!['b', 'c'], vec!['d']]
    );
    assert!(parse_side("a(bc").is_err());
    assert!(parse_equation("ab->bc->cd").is_err());

    let (lhs, rhs) = parse_equation("a(bc)->(ba)c").unwrap();
    assert_eq!(lhs.len(), 2);
    assert_eq!(rhs.len(), 2);

    let mut sizes = BTreeMap::new();
    sizes.insert('b', 3);
    let dims = get_einshape_dims(&lhs, &[2, 12], &sizes).unwrap();
    assert_eq!(dims[&'a'], 2);
    assert_eq!(dims[&'b'], 3);
    assert_eq!(dims[&'c'], 4);

    assert_eq!(
        SplitDims { index: 1, sizes: vec![3, 4] }.transform_shape(&[2, 12]),
        vec![2, 3, 4]
    );
    assert_eq!(
        MergeDims { index: 0, count: 2 }.transform_shape(&[2, 3, 4]),
        vec![6, 4]
    );
    assert_eq!(
        Transpose { permutation: vec![2, 0, 1] }.transform_shape(&[2, 3, 4]),
        vec![4, 2, 3]
    );
}
