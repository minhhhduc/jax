use std::sync::Arc;

use num_bigint::BigInt;

use jax::_src::array_refs::{
    array_ref, normalize_indexer, validate_gradient_binding, validate_ref_call, GradientBinding,
    RefCallContract,
};
use jax::_src::core::{CoreIrValue, PySliceSpec, SourceErrorClass};
use jax::_src::state::indexing::{DimIndexerInput, IndexerValue};
use jax::_src::r#ref::{addupdate, freeze, free_ref, get, set, swap};

fn scalar_index(value: i64) -> IndexerValue {
    IndexerValue::new(Arc::new(BigInt::from(value)) as CoreIrValue, Vec::new())
}

#[test]
fn ref_lifecycle_and_full_buffer_operations_match_source_contract() {
    let reference = array_ref(10_i32).unwrap();
    assert_eq!(get(&reference, None).unwrap(), 10);
    assert_eq!(swap(&reference, None, 20).unwrap(), 10);
    set(&reference, None, 30).unwrap();
    addupdate(&reference, None, 12).unwrap();
    assert_eq!(get(&reference, None).unwrap(), 42);

    assert_eq!(freeze(&reference).unwrap(), 42);
    assert!(!reference.is_alive());
    assert_eq!(get(&reference, None).unwrap_err().source_class(), Some(SourceErrorClass::ValueError));

    let released = array_ref(1_i32).unwrap();
    free_ref(&released).unwrap();
    assert!(get(&released, None).is_err());
}

#[test]
fn numpy_index_contract_delegates_shape_and_bounds_to_ndindexer() {
    let shape = vec![BigInt::from(2), BigInt::from(3)];
    let full = normalize_indexer(None, &shape).unwrap();
    assert_eq!(full.indices().len(), 2);

    let indexed = normalize_indexer(
        Some(&[
            DimIndexerInput::Value(scalar_index(1)),
            DimIndexerInput::Slice(PySliceSpec::new(Some(BigInt::from(0)), None, None)),
        ]),
        &shape,
    )
    .unwrap();
    assert!(indexed.validate());

    let error = normalize_indexer(
        Some(&[DimIndexerInput::Value(scalar_index(2))]),
        &[BigInt::from(2)],
    )
    .unwrap_err();
    assert_eq!(error.source_class(), Some(SourceErrorClass::ValueError));
    assert_eq!(error.to_string(), "Out of bound indexer: idx=2, dim=2.");
}

#[test]
fn ref_call_restrictions_preserve_aliasing_and_transform_guards() {
    let duplicate = RefCallContract {
        duplicate_args: Some((0, 1)),
        ..Default::default()
    };
    assert!(validate_ref_call(&duplicate).unwrap_err().to_string().contains("both flat index 0 and flat index 1"));

    for contract in [
        RefCallContract { returns_ref: true, ..Default::default() },
        RefCallContract { freezes_outside_creation_scope: true, ..Default::default() },
        RefCallContract { closes_ref_under_vmap: true, ..Default::default() },
        RefCallContract { remats_impure_function: true, ..Default::default() },
        RefCallContract { writes_differentiable_value: true, ..Default::default() },
    ] {
        assert_eq!(validate_ref_call(&contract).unwrap_err().source_class(), Some(SourceErrorClass::ValueError));
    }
}

#[test]
fn vjp_with_refs_preserves_ref_value_and_dont_want_modes() {
    assert_eq!(
        validate_gradient_binding(true, Some(GradientBinding::Ref), true).unwrap(),
        GradientBinding::Ref
    );
    assert_eq!(
        validate_gradient_binding(true, Some(GradientBinding::DontWant), true).unwrap(),
        GradientBinding::DontWant
    );
    assert!(validate_gradient_binding(true, None, false).is_err());
    assert!(validate_gradient_binding(true, Some(GradientBinding::Value), true).is_err());
    assert_eq!(
        validate_gradient_binding(false, None, false).unwrap(),
        GradientBinding::Value
    );
}
