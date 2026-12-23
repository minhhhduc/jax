use std::sync::Arc;

use num_bigint::BigInt;

use jax::_src::core::{
    AbstractValue, AbstractValueRef, CoreError, CoreIrError, CoreIrValue, ShapedArray,
    SourceErrorClass, mapped_aval, unmapped_aval,
};
use jax::_src::dtypes::DType;
use jax::_src::tree_util::RustTreeTuple;

fn dims(values: &[i64]) -> Vec<BigInt> {
    values.iter().map(|value| BigInt::from(*value)).collect()
}

#[test]
fn short_strings_use_source_dtype_names() {
    let array = ShapedArray::new(dims(&[2, 3]), DType::Float32, false);
    assert_eq!(array.str_short(false, false).unwrap(), "float32[2,3]");
    assert_eq!(array.str_short(true, false).unwrap(), "f32[2,3]");

    let scalar = ShapedArray::new(Vec::new(), DType::Int64, true);
    assert_eq!(scalar.str_short(false, false).unwrap(), "int64[]");
    assert_eq!(scalar.str_short(true, false).unwrap(), "i64[]");
    assert!(scalar.weak_type());

    // `void` dtypes render as `float0`, matching `str_short_aval`.
    let float0 = ShapedArray::new(dims(&[1]), DType::Float0, false);
    assert_eq!(float0.str_short(false, false).unwrap(), "float0[1]");

    // The trait object keeps the concrete implementation.
    let reference = AbstractValueRef::new(array.clone());
    assert_eq!(reference.str_short(true, false).unwrap(), "f32[2,3]");
    assert_eq!(reference.str_short(false, false).unwrap(), "float32[2,3]");
}

#[test]
fn update_keeps_unspecified_components() {
    let array = ShapedArray::new(dims(&[2]), DType::Float32, false);
    let updated = array.update(Some(dims(&[3, 4])), None, None, None);
    assert_eq!(updated.shape(), &dims(&[3, 4]));
    assert_eq!(updated.dtype(), DType::Float32);
    assert!(!updated.weak_type());

    let retyped = array.update(None, Some(DType::Int32), Some(true), None);
    assert_eq!(retyped.shape(), &dims(&[2]));
    assert_eq!(retyped.dtype(), DType::Int32);
    assert!(retyped.weak_type());

    let reference = AbstractValueRef::new(array.clone());
    let weak = reference.update_weak_type(true);
    assert_eq!(weak.str_short(false, false).unwrap(), "float32[2]");
    assert_eq!(
        reference
            .update(&[("weak_type".to_owned(), Arc::new(true) as CoreIrValue)])
            .unwrap()
            .str_short(false, false)
            .unwrap(),
        "float32[2]"
    );
    assert_eq!(
        reference
            .update(&[
                (
                    "shape".to_owned(),
                    Arc::new(RustTreeTuple(vec![
                        Arc::new(BigInt::from(4)) as CoreIrValue,
                        Arc::new(BigInt::from(5)) as CoreIrValue,
                    ])) as CoreIrValue,
                ),
                ("dtype".to_owned(), Arc::new(DType::Int8) as CoreIrValue),
            ])
            .unwrap()
            .str_short(false, false)
            .unwrap(),
        "int8[4,5]"
    );
}

#[test]
fn equality_and_hashing_follow_the_fields() {
    let base = ShapedArray::new(dims(&[2]), DType::Float32, false);
    let same = ShapedArray::new(dims(&[2]), DType::Float32, false);
    assert_eq!(base, same);

    let weak = ShapedArray::new(dims(&[2]), DType::Float32, true);
    assert_ne!(base, weak);
    let other_dtype = ShapedArray::new(dims(&[2]), DType::Float64, false);
    assert_ne!(base, other_dtype);
    let other_shape = ShapedArray::new(dims(&[3]), DType::Float32, false);
    assert_ne!(base, other_shape);

    let sharded = base.update(None, None, None, Some(Some(Arc::new(1_u8) as CoreIrValue)));
    assert_ne!(base, sharded);
    let same_handle = sharded.sharding().unwrap().clone();
    let sharded_again = base.update(None, None, None, Some(Some(same_handle)));
    assert_eq!(sharded, sharded_again);
}

#[test]
fn mapped_and_unmapped_aval_move_a_single_axis() {
    let array = ShapedArray::new(dims(&[2, 3]), DType::Float32, false);
    let mapped = mapped_aval(2, 0, &array).unwrap();
    assert_eq!(mapped.shape(), &dims(&[3]));

    let restored = unmapped_aval(2, 0, &mapped).unwrap();
    assert_eq!(restored, array);

    match unmapped_aval(2, 3, &mapped) {
        Err(CoreIrError::ValueError { message }) => {
            assert!(message.contains("out of bounds"), "{message}")
        }
        other => panic!("unexpected result {other:?}"),
    }

    let mismatch = mapped_aval(5, 0, &array).unwrap_err();
    match mismatch {
        CoreIrError::ValueError { message } => {
            assert!(
                message.contains("does not match the batch size"),
                "{message}"
            )
        }
        other => panic!("unexpected error {other:?}"),
    }
}

#[test]
fn shaped_array_renders_repr_and_str() {
    let array = ShapedArray::new(dims(&[2, 3]), DType::Float32, false);
    assert_eq!(array.repr(), "ShapedArray(float32[2,3])");
    assert_eq!(array.str_value(), "float32[2,3]");
    assert_eq!(array.ndim(), 2);
    assert_eq!(array.size(), BigInt::from(6));
    assert_eq!(array.len().unwrap(), BigInt::from(2));
    assert_eq!(ShapedArray::ARRAY_ABSTRACTION_LEVEL, 2);

    let weak = ShapedArray::new(Vec::new(), DType::Float32, true);
    assert_eq!(weak.repr(), "ShapedArray(float32[], weak_type=True)");
    assert_eq!(weak.str_value(), "~float32[]");
    assert_eq!(weak.size(), BigInt::from(1));
    let error = weak.len().unwrap_err();
    match error {
        CoreError::Source(source) => {
            assert_eq!(source.class(), SourceErrorClass::TypeError);
            assert_eq!(source.message(), "len() of unsized object");
        }
        other => panic!("unexpected error {other:?}"),
    }

    let empty = ShapedArray::new(dims(&[0, 3]), DType::Int32, false);
    assert_eq!(empty.size(), BigInt::from(0));
}

#[test]
fn memory_space_and_layout_participate_in_short_form() {
    let array = ShapedArray::new(dims(&[2]), DType::Float32, false);
    let host = array.update_options(Some(jax::_src::core::MemorySpace::Host), None, None);
    assert_eq!(host.str_short(false, false).unwrap(), "float32<host>[2]");
    assert!(host.repr().contains("<host>"));
    assert_ne!(array, host);

    let with_layout = array.update_options(None, Some(Some(Arc::new(7_u8) as CoreIrValue)), None);
    assert_eq!(with_layout.str_short(false, false).unwrap(), "float32[2]");
    assert_ne!(array, with_layout);

    let manual = array.update_options(None, None, Some(Some(Arc::new(1_u8) as CoreIrValue)));
    assert_ne!(array, manual);
}

#[test]
fn tangent_aval_maps_dtypes_like_the_source() {
    let float = ShapedArray::new(dims(&[2]), DType::Float32, true);
    let tangent = float.tangent_aval();
    assert_eq!(tangent.str_short(false, false).unwrap(), "float32[2]");
    assert!(tangent.weak_type());
    assert_eq!(tangent.shape(), &dims(&[2]));
    assert_eq!(
        float
            .to_tangent_aval()
            .unwrap()
            .str_short(false, false)
            .unwrap(),
        "float32[2]"
    );

    let integer = ShapedArray::new(dims(&[3]), DType::Int32, false);
    assert_eq!(
        integer.tangent_aval().str_short(false, false).unwrap(),
        "float0[3]"
    );
    assert_eq!(
        integer
            .to_tangent_aval()
            .unwrap()
            .str_short(false, false)
            .unwrap(),
        "float0[3]"
    );

    match integer.to_ct_aval() {
        Err(CoreIrError::UnsupportedProvider { operation }) => {
            assert_eq!(operation, "primal_sharding_to_cotangent_sharding")
        }
        other => panic!("unexpected result {other:?}"),
    }

    // Unchanged weak type keeps the handle identity.
    let reference = AbstractValueRef::new(integer.clone());
    let same = reference.update_weak_type(false);
    assert!(same.ptr_eq(&reference));
}

#[test]
fn typematch_compares_layout_axis_type_and_memory_space() {
    let base = AbstractValueRef::new(ShapedArray::new(dims(&[2]), DType::Float32, false));
    let other_dtype = AbstractValueRef::new(ShapedArray::new(dims(&[2]), DType::Float64, false));
    assert!(jax::_src::core::typematch(&base, &other_dtype, true));

    let layout = Arc::new(1_u8) as CoreIrValue;
    let with_layout = AbstractValueRef::new(match base.comparison() {
        Some(comparison) => ShapedArray::new_with(
            comparison.shape,
            comparison.dtype,
            false,
            comparison.sharding,
            comparison.manual_axis_type,
            comparison.memory_space,
            Some(layout.clone()),
        ),
        None => unreachable!("ShapedArray exposes its comparison fields"),
    });
    assert!(!jax::_src::core::typematch(&base, &with_layout, true));
    assert!(!jax::_src::core::typematch(&base, &with_layout, false));

    let with_axis_type = AbstractValueRef::new(match base.comparison() {
        Some(comparison) => ShapedArray::new_with(
            comparison.shape,
            comparison.dtype,
            false,
            comparison.sharding,
            Some(Arc::new(2_u8) as CoreIrValue),
            comparison.memory_space,
            comparison.layout,
        ),
        None => unreachable!("ShapedArray exposes its comparison fields"),
    });
    assert!(!jax::_src::core::typematch(&base, &with_axis_type, true));

    let host = AbstractValueRef::new(match base.comparison() {
        Some(comparison) => ShapedArray::new_with(
            comparison.shape,
            comparison.dtype,
            false,
            comparison.sharding,
            comparison.manual_axis_type,
            jax::_src::core::MemorySpace::Host,
            comparison.layout,
        ),
        None => unreachable!("ShapedArray exposes its comparison fields"),
    });
    assert!(!jax::_src::core::typematch(&base, &host, true));
    assert!(!jax::_src::core::typematch(&base, &host, false));
}
