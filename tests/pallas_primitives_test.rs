//! Port checks for `jax/_src/pallas/primitives.py`.

use std::any::Any;
use std::sync::{Arc, RwLock};

use indexmap::IndexMap;
use num_bigint::BigInt;

use jax::_src::core::{
    AbstractValueRef, CoreIrError, CoreIrValue, Effects, Jaxpr, JaxprConstructionRuntime,
    JaxprEqnContext, JaxprEqnContextProvider, JaxprParams, ShapedArray, SourceError, Var,
    new_jaxpr_eqn, primitive, Atom,
};
use jax::_src::dtypes::DType;
use jax::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
use jax::_src::lax::lax::PrecisionLike;
use jax::_src::pallas::core::{self, GridAxis, MemorySpace, ScratchShape};
use jax::_src::pallas::primitives::{
    NumPrograms, TransformsParam, check_debug_print_format, debug_print, dot, get_global_abstract_eval,
    handle_small, load_abstract_eval, multiple_of, num_programs, pad_values_to_avoid_dynamic_slice_oob_shift,
    program_id, reciprocal, run_scoped_abstract_eval, swap_abstract_eval,
    uninitialized_value, unpad_values_to_avoid_dynamic_slice_oob_shift,
    transform_semaphore, check_sem_avals, transforms_param,
    check_semaphore_device_id, check_semaphore_signal_value, check_semaphore_wait_value,
    semaphore_read_abstract_eval,
    semaphore_signal_abstract_eval, semaphore_wait_abstract_eval,
};
use jax::_src::pretty_printer::{self as pp, Doc};
use jax::_src::state::types::Transform;
use jax::_src::state::types::{ReadEffect, WriteEffect};

fn f32_arr(shape: &[usize], data: Vec<f32>) -> CoreIrValue {
    let dims: Vec<isize> = shape.iter().map(|dim| *dim as isize).collect();
    Arc::new(NdArrayValue::from_vec_f32(data).reshape(&dims).unwrap()) as CoreIrValue
}

fn i32_arr(shape: &[usize], data: Vec<i32>) -> CoreIrValue {
    let dims: Vec<isize> = shape.iter().map(|dim| *dim as isize).collect();
    Arc::new(NdArrayValue::from_vec_i32(data).reshape(&dims).unwrap()) as CoreIrValue
}

fn host(value: &CoreIrValue) -> &NdArrayValue {
    (&**value as &dyn Any)
        .downcast_ref::<NdArrayValue>()
        .expect("expected NdArrayValue")
}

fn source_error(error: CoreIrError) -> SourceError {
    match error {
        CoreIrError::Source(error) => error,
        other => panic!("expected a source error, got {other:?}"),
    }
}

fn shaped(shape: &[usize], dtype: DType) -> AbstractValueRef {
    AbstractValueRef::new(ShapedArray::new(
        shape.iter().map(|&dim| BigInt::from(dim)).collect(),
        dtype,
        false,
    ))
}

fn params(entries: Vec<(&str, CoreIrValue)>) -> JaxprParams {
    Arc::new(RwLock::new(
        entries
            .into_iter()
            .map(|(key, value)| (key.to_owned(), value))
            .collect(),
    ))
}

/// A test transform that drops axis 0 (enough to exercise the transform chain).
#[derive(Debug)]
struct DropAxis;

impl Transform for DropAxis {
    fn transform_type(&self, x: &AbstractValueRef) -> Result<AbstractValueRef, CoreIrError> {
        let comparison = x.comparison().ok_or_else(|| {
            CoreIrError::Source(SourceError::new(
                jax::_src::core::SourceErrorClass::TypeError,
                "expected a shaped aval",
            ))
        })?;
        let mut shape = comparison.shape;
        if !shape.is_empty() {
            shape.remove(0);
        }
        Ok(AbstractValueRef::new(ShapedArray::new(
            shape,
            comparison.dtype,
            comparison.weak_type,
        )))
    }

    fn pretty_print(&self, _context: &jax::_src::core::JaxprPpContext) -> Doc {
        pp::text("drop_axis", None, None, None)
    }
}

#[test]
fn program_id_and_num_programs_read_the_grid_environment() {
    let context = core::PallasGridContext {
        grid: vec![
            core::GridMappingDim::Static(4),
            core::GridMappingDim::Dynamic(core::DYNAMIC_GRID_DIM),
        ],
        mapped_dims: Vec::new(),
    };
    core::with_grid_context(context.clone(), || {
        // Outside a grid env the index is only available natively.
        let error = program_id(0).unwrap_err();
        assert_eq!(
            source_error(error).class(),
            jax::_src::core::SourceErrorClass::NotImplementedError
        );
        assert_eq!(num_programs(0).unwrap(), NumPrograms::Static(4));
        assert_eq!(num_programs(1).unwrap(), NumPrograms::Dynamic);
        let error = num_programs(2).unwrap_err();
        assert!(source_error(error).message().contains("out of bounds"));

        core::grid_env(vec![GridAxis::concrete(2, 4)], || {
            let index = program_id(0).unwrap();
            let index = (&*index as &dyn Any)
                .downcast_ref::<BigInt>()
                .expect("grid index value");
            assert_eq!(*index, BigInt::from(2));
            assert_eq!(num_programs(0).unwrap(), NumPrograms::Static(4));
        });
    });
}

#[test]
fn multiple_of_is_the_identity_hint() {
    let operand = f32_arr(&[2], vec![1.0, 2.0]);
    let out = multiple_of(&operand, &[8]).unwrap();
    assert!(Arc::ptr_eq(&operand, &out));
}

#[test]
fn uninitialized_values_follow_the_dtype() {
    let value = uninitialized_value(&[2], DType::Float32).unwrap();
    let NdArrayStorage::F32(values) = host(&value).storage() else {
        panic!("expected f32 storage");
    };
    assert!(values.iter().all(|value| value.is_nan()));

    let value = uninitialized_value(&[1], DType::Int8).unwrap();
    let NdArrayStorage::I8(values) = host(&value).storage() else {
        panic!("expected i8 storage");
    };
    assert_eq!(values, &[i8::MIN]);

    let value = uninitialized_value(&[1], DType::Bool).unwrap();
    let NdArrayStorage::Bool(values) = host(&value).storage() else {
        panic!("expected bool storage");
    };
    assert_eq!(values, &[false]);

    // The semaphore interpret dtype gets zeros, not the integer minimum.
    let value = uninitialized_value(&[1], core::SEMAPHORE_INTERPRET_DTYPE).unwrap();
    let NdArrayStorage::I16(values) = host(&value).storage() else {
        panic!("expected i16 storage");
    };
    assert_eq!(values, &[0]);

}

#[test]
fn dynamic_slice_padding_adds_and_removes_uninitialized_tail() {
    let value = f32_arr(&[3], vec![1.0, 2.0, 3.0]);
    let padded = pad_values_to_avoid_dynamic_slice_oob_shift(&value, &[2], false).unwrap();
    assert_eq!(host(&padded).shape(), &[5]);
    let NdArrayStorage::F32(values) = host(&padded).storage() else {
        panic!("expected f32 storage");
    };
    assert_eq!(&values[..3], &[1.0, 2.0, 3.0]);
    assert!(values[3].is_nan() && values[4].is_nan());

    let unpadded = unpad_values_to_avoid_dynamic_slice_oob_shift(&padded, &[2]).unwrap();
    assert_eq!(host(&unpadded).shape(), &[3]);

    let overflow = pad_values_to_avoid_dynamic_slice_oob_shift(
        &value,
        &[usize::MAX],
        false,
    )
    .unwrap_err();
    assert_eq!(
        source_error(overflow).class(),
        jax::_src::core::SourceErrorClass::OverflowError
    );

    let overflow = uninitialized_value(&[usize::MAX, 2], DType::Float32).unwrap_err();
    assert_eq!(
        source_error(overflow).class(),
        jax::_src::core::SourceErrorClass::OverflowError
    );
}

#[test]
fn debug_print_format_validation_matches_the_source() {
    assert!(check_debug_print_format("value: {} {}", 2).is_ok());
    assert!(check_debug_print_format("no placeholders", 0).is_ok());
    assert!(check_debug_print_format("escaped {{}}", 0).is_ok());
    assert!(check_debug_print_format("{{ {} }}", 1).is_ok());
    assert!(source_error(check_debug_print_format("{", 0).unwrap_err())
        .message()
        .contains("Single '{'"));
    assert!(source_error(check_debug_print_format("}", 0).unwrap_err())
        .message()
        .contains("Single '}'"));
    let error = check_debug_print_format("{}", 0).unwrap_err();
    assert_eq!(
        source_error(error).class(),
        jax::_src::core::SourceErrorClass::TypeError
    );
    assert!(source_error(check_debug_print_format("{}", 0).unwrap_err())
        .message()
        .contains("expects 1 argument, but got 0"));
    assert!(source_error(check_debug_print_format("{} {}", 1).unwrap_err())
        .message()
        .contains("expects 2 arguments, but got 1"));
    assert!(source_error(check_debug_print_format("{:d}", 1).unwrap_err())
        .message()
        .contains("format specs or conversions"));
    assert!(source_error(check_debug_print_format("{0}", 1).unwrap_err())
        .message()
        .contains("reference arguments by position or name"));

    let error = debug_print("x = {}", &[]).unwrap_err();
    assert!(source_error(error).message().contains("backend debugging hooks"));
}

#[test]
fn dot_and_reciprocal_compute_with_source_dtypes() {
    let a = i32_arr(&[2, 3], vec![1, 2, 3, 4, 5, 6]);
    let b = i32_arr(&[3, 2], vec![1, 0, 0, 1, 1, 1]);
    let out = dot(&a, &b, false, false, None, None).unwrap();
    assert_eq!(host(&out).dtype(), DType::Int32);
    let NdArrayStorage::I32(values) = host(&out).storage() else {
        panic!("expected i32 storage");
    };
    // [[1, 2, 3], [4, 5, 6]] @ [[1,0],[0,1],[1,1]] = [[4,5],[10,11]].
    assert_eq!(values, &[4, 5, 10, 11]);

    let a = f32_arr(&[1, 2], vec![1.0, 2.0]);
    let b = f32_arr(&[2, 1], vec![3.0, 4.0]);
    let out = dot(&a, &b, false, false, None, None).unwrap();
    assert_eq!(host(&out).dtype(), DType::Float32);
    let NdArrayStorage::F32(values) = host(&out).storage() else {
        panic!("expected f32 storage");
    };
    assert_eq!(values, &[11.0]);

    let error = dot(&a, &b, false, false, Some(true), Some(&PrecisionLike::parse("high").unwrap()))
        .unwrap_err();
    assert!(source_error(error)
        .message()
        .contains("Only one of allow_tf32 and precision can be specified"));
    let vector = f32_arr(&[2], vec![1.0, 2.0]);
    assert!(source_error(dot(&vector, &vector, false, false, None, None).unwrap_err())
        .message()
        .contains("must be 2D arrays"));

    let out = reciprocal(&f32_arr(&[2], vec![2.0, 4.0]), false, true).unwrap();
    let NdArrayStorage::F32(values) = host(&out).storage() else {
        panic!("expected f32 storage");
    };
    assert_eq!(values, &[0.5, 0.25]);

    assert_eq!(handle_small(DType::Int4), DType::Int8);
    assert_eq!(handle_small(DType::Float8E4M3B11Fnuz), DType::Bfloat16);
    assert_eq!(handle_small(DType::Float32), DType::Float32);
}

#[test]
fn load_and_swap_abstract_rules_type_the_transformed_ref() {
    let ref_aval = shaped(&[3, 4], DType::Float32);
    let transforms = vec![Arc::new(DropAxis) as Arc<dyn Transform>];

    let out = load_abstract_eval(
        &[&ref_aval],
        &params(vec![("transforms", transforms_param(transforms.clone()))]),
    )
    .unwrap();
    assert_eq!(out.comparison().unwrap().shape, vec![BigInt::from(4)]);

    // A mask must broadcast to the load shape; [3] does not.
    let bad_mask = shaped(&[3], DType::Bool);
    let error = load_abstract_eval(
        &[&ref_aval, &bad_mask],
        &params(vec![("transforms", transforms_param(transforms.clone()))]),
    )
    .unwrap_err();
    assert!(error
        .message()
        .contains("Cannot broadcast mask shape [3] to load shape [4]"));
    let good_mask = shaped(&[4], DType::Bool);
    assert!(load_abstract_eval(
        &[&ref_aval, &good_mask],
        &params(vec![("transforms", transforms_param(transforms.clone()))]),
    )
    .is_ok());

    // Swap requires the value to match the transformed ref.
    let value = shaped(&[4], DType::Float32);
    let out = swap_abstract_eval(
        &[&ref_aval, &value],
        &params(vec![("transforms", transforms_param(transforms.clone()))]),
    )
    .unwrap();
    assert_eq!(out.comparison().unwrap().shape, vec![BigInt::from(4)]);
    let bad_value = shaped(&[5], DType::Float32);
    let error = swap_abstract_eval(
        &[&ref_aval, &bad_value],
        &params(vec![("transforms", transforms_param(transforms))]),
    )
    .unwrap_err();
    assert!(error.message().contains("Invalid shape for `swap`"));

    // Transforms are required.
    let error = load_abstract_eval(&[&ref_aval], &params(Vec::new())).unwrap_err();
    assert!(error.message().contains("require a transforms parameter"));
    let _ = TransformsParam(Vec::new());
}

#[test]
fn load_and_swap_primitives_preserve_state_effects() {
    let ref_aval = shaped(&[3, 4], DType::Float32);
    let transforms = transforms_param(vec![Arc::new(DropAxis) as Arc<dyn Transform>]);
    let load_primitive = jax::_src::pallas::primitives::load_p()
        .as_primitive()
        .unwrap();
    let load_result = jax::_src::core::primitive_abstract_eval(
        &load_primitive,
        &[Arc::new(ref_aval.clone()) as CoreIrValue],
        &params(vec![("transforms", transforms)]),
    )
    .unwrap();
    let load_items = load_result
        .downcast_ref::<jax::_src::core::JaxprTuple>()
        .expect("effectful load result")
        .items();
    let load_effects = load_items[1]
        .downcast_ref::<Effects>()
        .expect("load effects");
    assert!(load_effects.iter().any(|effect| {
        effect
            .downcast_ref::<ReadEffect>()
            .is_some_and(|effect| effect.input() == 0)
    }));

    let transforms = transforms_param(vec![Arc::new(DropAxis) as Arc<dyn Transform>]);
    let swap_primitive = jax::_src::pallas::primitives::swap_p()
        .as_primitive()
        .unwrap();
    let swap_result = jax::_src::core::primitive_abstract_eval(
        &swap_primitive,
        &[
            Arc::new(ref_aval) as CoreIrValue,
            Arc::new(shaped(&[4], DType::Float32)) as CoreIrValue,
        ],
        &params(vec![("transforms", transforms)]),
    )
    .unwrap();
    let swap_items = swap_result
        .downcast_ref::<jax::_src::core::JaxprTuple>()
        .expect("effectful swap result")
        .items();
    let swap_effects = swap_items[1]
        .downcast_ref::<Effects>()
        .expect("swap effects");
    assert!(swap_effects.iter().any(|effect| {
        effect
            .downcast_ref::<WriteEffect>()
            .is_some_and(|effect| effect.input() == 0)
    }));
}

#[test]
fn semaphores_and_globals_check_their_avals() {
    let semaphore = shaped(&[], DType::Int16);
    assert!(check_sem_avals(&semaphore).is_ok());
    assert!(check_sem_avals(&shaped(&[4], DType::Int16)).is_ok());
    let error = check_sem_avals(&shaped(&[], DType::Float32)).unwrap_err();
    assert!(source_error(error)
        .message()
        .contains("interpreted semaphore dtype int16"));
    let error = check_sem_avals(&shaped(&[2, 2], DType::Int16)).unwrap_err();
    assert!(source_error(error)
        .message()
        .contains("Semaphore should be a scalar ref or contain a single dimension"));
    let transformed =
        transform_semaphore(&shaped(&[4], DType::Int16), &[Arc::new(DropAxis) as Arc<dyn Transform>])
            .unwrap();
    assert!(transformed.comparison().unwrap().shape.is_empty());

    let signal_effects = semaphore_signal_abstract_eval(
        &semaphore,
        &[],
        DType::Int32,
        &[DType::Int32],
    )
    .unwrap();
    assert!(signal_effects.contains(jax::_src::pallas::primitives::sem_effect()));
    assert!(signal_effects.contains(core::comms_effect()));
    let error = semaphore_signal_abstract_eval(&semaphore, &[], DType::Int16, &[]).unwrap_err();
    assert!(error.message().contains("Must signal an int32 value"));
    let error = semaphore_wait_abstract_eval(&semaphore, &[], DType::Float32).unwrap_err();
    assert!(error.message().contains("Must wait an int32 value"));

    let aval = get_global_abstract_eval(&ScratchShape::MemorySpace(
        MemorySpace::Any,
        vec![8],
        DType::Float32,
    ))
    .unwrap();
    assert_eq!(aval.comparison().unwrap().shape, vec![BigInt::from(8)]);
    let error = get_global_abstract_eval(&ScratchShape::BlockSpec(
        core::BlockSpec::empty(),
    ))
    .unwrap_err();
    assert!(source_error(error)
        .message()
        .contains("does not accept a BlockSpec scratch shape"));
}

struct EmptyCtxProvider;

impl JaxprEqnContextProvider for EmptyCtxProvider {
    fn current_xla_metadata(&self) -> Result<Option<Vec<(String, CoreIrValue)>>, SourceError> {
        Ok(None)
    }
    fn jaxpr_eqn_ctx_values(&self) -> Result<Vec<CoreIrValue>, SourceError> {
        Ok(Vec::new())
    }
}

impl JaxprConstructionRuntime for EmptyCtxProvider {
    fn enable_checks(&self) -> bool {
        false
    }
}

#[test]
fn run_scoped_abstract_eval_returns_the_scoped_outputs() {
    let aval = |dtype: DType| AbstractValueRef::new(ShapedArray::new(Vec::new(), dtype, false));
    let x = Var::new(aval(DType::Float32));
    let out = Var::new(aval(DType::Float32));
    let provider = EmptyCtxProvider;
    let jaxpr = Jaxpr::new_normal(
        &provider,
        Vec::new(),
        vec![x.clone()],
        vec![Atom::Var(out.clone())],
        vec![new_jaxpr_eqn(
            vec![Atom::Var(x)],
            vec![out],
            jax::_src::core::PrimitiveRef::from(&primitive("copy")),
            IndexMap::new(),
            Effects::new(),
            Some(jax::_src::source_info_util::new_source_info()),
            JaxprEqnContext::new(&provider).unwrap(),
        )],
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap();
    let params = params(vec![(
        "jaxpr",
        Arc::new(jaxpr) as CoreIrValue,
    )]);
    let outs = run_scoped_abstract_eval(&[], &params).unwrap();
    assert_eq!(outs.len(), 1);
    assert_eq!(outs[0].comparison().unwrap().dtype, DType::Float32);
}

#[test]
fn semaphore_read_and_value_checks() {
    let read = semaphore_read_abstract_eval();
    let comparison = read.comparison().expect("shaped aval");
    assert!(comparison.shape.is_empty());
    assert_eq!(comparison.dtype, DType::Int32);

    assert!(check_semaphore_signal_value(DType::Int32).is_ok());
    assert!(source_error(check_semaphore_signal_value(DType::Float32).unwrap_err())
        .message()
        .contains("Must signal an int32 value, but got float32"));
    assert!(check_semaphore_wait_value(DType::Int32).is_ok());
    assert!(source_error(check_semaphore_wait_value(DType::Float32).unwrap_err())
        .message()
        .contains("Must wait an int32 value."));
    assert!(check_semaphore_device_id(DType::Int32).is_ok());
    assert!(source_error(check_semaphore_device_id(DType::Int64).unwrap_err())
        .message()
        .contains("`device_id`s must be an int32 value, but got int64"));
}
