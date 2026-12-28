//! Port checks for `jax/_src/pallas/hlo_interpreter.py`.

use std::any::Any;
use std::sync::Arc;

use jax::_src::core::{
    AbstractValueRef, CoreIrError, CoreIrValue, Jaxpr, JaxprParams, MemorySpace, ShapedArray,
    SourceError, primitive,
};
use jax::_src::dtypes::DType;
use jax::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
use jax::_src::pallas::hlo_interpreter::{
    HopRecurse, LogicalDType, dynamic_slice, dynamic_update_slice, eval_jaxpr_recursive,
    get_hop_rule, get_next_indices, kernel_to_hlo_jaxpr, logical_aval_to_interpret_mode_aval,
    logical_to_interpret_mode_dtype, make_hop_rule, pad_to_block_dimension,
    pallas_call_hlo_interpret,
};
use jax::_src::state::types::AbstractRef;

fn source_error(error: CoreIrError) -> SourceError {
    match error {
        CoreIrError::Source(error) => error,
        other => panic!("expected a source error, got {other:?}"),
    }
}

fn f32_arr(shape: &[usize], data: Vec<f32>) -> CoreIrValue {
    let dims: Vec<isize> = shape.iter().map(|&dim| dim as isize).collect();
    Arc::new(NdArrayValue::from_vec_f32(data).reshape(&dims).unwrap()) as CoreIrValue
}

fn i32_scalar(value: i32) -> CoreIrValue {
    Arc::new(NdArrayValue::from_vec_i32(vec![value])) as CoreIrValue
}

fn f32_data(value: &CoreIrValue) -> Vec<f32> {
    let host = (&**value as &dyn Any)
        .downcast_ref::<NdArrayValue>()
        .expect("host array");
    match host.storage() {
        NdArrayStorage::F32(values) => values.clone(),
        other => panic!("expected f32 storage, got {other:?}"),
    }
}

fn shape_of(value: &CoreIrValue) -> Vec<usize> {
    (&**value as &dyn Any)
        .downcast_ref::<NdArrayValue>()
        .expect("host array")
        .shape()
        .to_vec()
}

#[test]
fn logical_dtypes_map_to_interpret_dtypes() {
    assert_eq!(
        logical_to_interpret_mode_dtype(LogicalDType::Semaphore),
        DType::Int16
    );
    assert_eq!(
        logical_to_interpret_mode_dtype(LogicalDType::BarrierSemaphore),
        DType::Int16
    );
    assert_eq!(
        logical_to_interpret_mode_dtype(LogicalDType::Builtin(DType::Float32)),
        DType::Float32
    );

    let aval = AbstractValueRef::new(ShapedArray::new(
        vec![num_bigint::BigInt::from(3)],
        DType::Int16,
        true,
    ));
    let converted = logical_aval_to_interpret_mode_aval(&aval, LogicalDType::Semaphore).unwrap();
    let comparison = converted.comparison().unwrap();
    assert_eq!(comparison.dtype, DType::Int16);
    assert!(comparison.weak_type);

    let inner = AbstractValueRef::new(ShapedArray::new(
        vec![num_bigint::BigInt::from(2)],
        DType::Float32,
        false,
    ));
    let reference = AbstractRef::new(inner, Some(MemorySpace::Device), None).unwrap();
    let reference = AbstractValueRef::new(reference);
    let converted =
        logical_aval_to_interpret_mode_aval(&reference, LogicalDType::Builtin(DType::Float32))
            .unwrap();
    let (converted_inner, memory_space) = converted.ref_parts().expect("still a ref");
    assert_eq!(memory_space, Some(MemorySpace::Device));
    assert_eq!(converted_inner.comparison().unwrap().dtype, DType::Float32);
}

#[test]
fn dynamic_slice_and_update_follow_the_block_shape() {
    // value (3, 4) row-major; slice (1, 2) at (1, 2) then squeeze axis 0.
    let value = f32_arr(&[3, 4], (0..12).map(|index| index as f32).collect());
    let sliced = dynamic_slice(
        &[i32_scalar(1), i32_scalar(2)],
        &[1, 2],
        &value,
        &[true, false],
    )
    .unwrap();
    assert_eq!(shape_of(&sliced), vec![2]);
    assert_eq!(f32_data(&sliced), vec![6.0, 7.0]);

    // Update the same window with [10, 20] broadcast over the non-squeezed dim.
    let update = f32_arr(&[2], vec![10.0, 20.0]);
    let updated = dynamic_update_slice(
        &[i32_scalar(1), i32_scalar(2)],
        &[1, 2],
        &value,
        &update,
        &[true, false],
    )
    .unwrap();
    assert_eq!(shape_of(&updated), vec![3, 4]);
    assert_eq!(
        f32_data(&updated),
        vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 10.0, 20.0, 8.0, 9.0, 10.0, 11.0]
    );
}

#[test]
fn grid_indices_increment_with_carry() {
    assert_eq!(get_next_indices(&[2, 3], &[0, 0]), vec![0, 1]);
    assert_eq!(get_next_indices(&[2, 3], &[0, 2]), vec![1, 0]);
    assert_eq!(get_next_indices(&[2, 3], &[1, 2]), vec![0, 0]);
    assert_eq!(get_next_indices(&[2], &[0]), vec![1]);
}

#[test]
fn pad_to_block_dimension_pads_with_uninitialized_values() {
    let value = f32_arr(&[3, 5], (0..15).map(|index| index as f32).collect());
    let padded = pad_to_block_dimension(&value, &[2, 4]).unwrap();
    assert_eq!(shape_of(&padded), vec![4, 8]);
    let values = f32_data(&padded);
    assert_eq!(values[0], 0.0);
    assert_eq!(values[4], 4.0);
    // Padding rows/columns are the uninitialized (NaN) filler.
    assert!(values[15].is_nan());

    // An already-aligned shape is returned unchanged.
    let aligned = pad_to_block_dimension(&f32_arr(&[4, 8], vec![0.0; 32]), &[2, 4]).unwrap();
    assert_eq!(shape_of(&aligned), vec![4, 8]);

    let error = pad_to_block_dimension(&value, &[2]).unwrap_err();
    assert!(source_error(error).message().contains("rank must match"));

    let zero_block = pad_to_block_dimension(&value, &[0, 4]).unwrap_err();
    assert!(matches!(
        zero_block,
        jax::_src::core::CoreIrError::Source(ref source)
            if source.class() == jax::_src::core::SourceErrorClass::ZeroDivisionError
    ));
}

struct EmptyCtxProvider;

impl jax::_src::core::JaxprEqnContextProvider for EmptyCtxProvider {
    fn current_xla_metadata(&self) -> Result<Option<Vec<(String, CoreIrValue)>>, SourceError> {
        Ok(None)
    }
    fn jaxpr_eqn_ctx_values(&self) -> Result<Vec<CoreIrValue>, SourceError> {
        Ok(Vec::new())
    }
}

impl jax::_src::core::JaxprConstructionRuntime for EmptyCtxProvider {
    fn enable_checks(&self) -> bool {
        false
    }
}

fn empty_jaxpr() -> Jaxpr {
    Jaxpr::new_normal(
        &EmptyCtxProvider,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        jax::_src::core::Effects::new(),
        None,
        false,
        None,
    )
    .unwrap()
}

struct NoRecurse;

impl HopRecurse for NoRecurse {
    fn recurse(
        &self,
        _jaxpr: &Jaxpr,
        _args: &[CoreIrValue],
    ) -> Result<Vec<CoreIrValue>, CoreIrError> {
        Ok(Vec::new())
    }
}

#[test]
fn hop_rules_are_registered_per_primitive() {
    let hop = primitive("test_hop");
    assert!(get_hop_rule(&jax::_src::core::PrimitiveRef::from(&hop)).is_none());
    make_hop_rule(
        &hop,
        Arc::new(|recurse: &dyn HopRecurse, _args: &[CoreIrValue], _params: &JaxprParams| {
            recurse.recurse(&empty_jaxpr(), &[])
        }),
    );
    let rule = get_hop_rule(&jax::_src::core::PrimitiveRef::from(&hop)).expect("registered");
    let out = rule(&NoRecurse, &[], &JaxprParams::default()).unwrap();
    assert!(out.is_empty());
}

#[test]
fn interpreter_boundaries_report_the_discharge_dependency() {
    for error in [
        kernel_to_hlo_jaxpr().unwrap_err(),
        eval_jaxpr_recursive().unwrap_err(),
        pallas_call_hlo_interpret().unwrap_err(),
    ] {
        assert_eq!(
            source_error(error).class(),
            jax::_src::core::SourceErrorClass::NotImplementedError
        );
    }
}
