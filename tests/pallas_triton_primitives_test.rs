//! Port checks for the pure `jax/_src/pallas/triton/primitives.py` rules.

use std::sync::Arc;

use jax::_src::core::{CoreIrValue, SourceError};
use jax::_src::dtypes::DType;
use jax::_src::ndarray_host::NdArrayValue;
use jax::_src::pallas::triton::primitives::{
    AtomicOpType, approx_tanh_asm, atomic_abstract_eval, atomic_cas_abstract_eval, barrier_effect,
    build_elementwise_inline_asm_contract, elementwise_inline_asm_abstract_eval,
    load_store_boundary, max_contiguous, validate_approx_tanh_platform, validate_max_contiguous,
};

fn source_error(error: jax::_src::core::CoreIrError) -> SourceError {
    match error {
        jax::_src::core::CoreIrError::Source(error) => error,
        other => panic!("expected a source error, got {other:?}"),
    }
}

#[test]
fn approx_tanh_selects_the_ptx_constraint() {
    assert_eq!(approx_tanh_asm(DType::Float16).unwrap().1, "h");
    assert_eq!(
        approx_tanh_asm(DType::Bfloat16).unwrap().0,
        "tanh.approx.bf16 $0, $1;"
    );
    assert_eq!(approx_tanh_asm(DType::Float32).unwrap().1, "f");
    assert_eq!(approx_tanh_asm(DType::Float64).unwrap().1, "d");
    assert!(
        source_error(approx_tanh_asm(DType::Int32).unwrap_err())
            .message()
            .contains("approx_tanh does not accept int32 arrays")
    );
}

#[test]
fn inline_asm_and_atomics_validate_their_operands() {
    let results =
        elementwise_inline_asm_abstract_eval(&[&[2, 3], &[2, 3]], &[vec![2, 3]], &[DType::Float32])
            .unwrap();
    assert_eq!(results, vec![(vec![2, 3], DType::Float32)]);
    let error =
        elementwise_inline_asm_abstract_eval(&[&[2, 3], &[2, 4]], &[vec![2, 3]], &[DType::Float32])
            .unwrap_err();
    assert!(
        source_error(error)
            .message()
            .contains("All arguments of elementwise_inline_asm must have the same shape")
    );

    assert_eq!(AtomicOpType::Xchg.value(), "xchg");
    assert!(
        source_error(
            atomic_abstract_eval(
                &[2],
                DType::Float16,
                &[2],
                DType::Float16,
                AtomicOpType::Xchg
            )
            .unwrap_err()
        )
        .message()
        .contains("`atomic_xchg` does not support f16.")
    );
    assert!(
        source_error(
            atomic_abstract_eval(&[2], DType::Bool, &[2], DType::Bool, AtomicOpType::Add)
                .unwrap_err()
        )
        .message()
        .contains("`atomic_add` does not support bool.")
    );
    assert!(
        source_error(
            atomic_abstract_eval(
                &[2],
                DType::Float32,
                &[3],
                DType::Float32,
                AtomicOpType::Add
            )
            .unwrap_err()
        )
        .message()
        .contains("Invalid shape for `swap`")
    );
    assert!(
        source_error(
            atomic_abstract_eval(&[2], DType::Float32, &[2], DType::Int32, AtomicOpType::Add)
                .unwrap_err()
        )
        .message()
        .contains("Invalid dtype for `swap`")
    );
    assert!(
        atomic_abstract_eval(
            &[4],
            DType::Float32,
            &[4],
            DType::Float32,
            AtomicOpType::Add
        )
        .is_ok()
    );
    // f16 is allowed for add.
    assert!(
        atomic_abstract_eval(
            &[4],
            DType::Float16,
            &[4],
            DType::Float16,
            AtomicOpType::Add
        )
        .is_ok()
    );

    let contract = build_elementwise_inline_asm_contract(
        "add.f32",
        "=f,f",
        1,
        &[&[2, 3]],
        &[vec![2, 3]],
        &[DType::Float32],
    )
    .unwrap();
    assert_eq!(contract.asm, "add.f32");
    assert_eq!(contract.constraints, "=f,f");
    assert_eq!(contract.pack, 1);
    assert!(
        source_error(
            build_elementwise_inline_asm_contract(
                "bad",
                "",
                1,
                &[&[2]],
                &[vec![2], vec![2]],
                &[DType::Float32],
            )
            .unwrap_err()
        )
        .message()
        .contains("result_shape_dtypes")
    );
}

#[test]
fn atomic_cas_requires_scalars() {
    assert_eq!(
        atomic_cas_abstract_eval(&[], &[], DType::Float32, &[], DType::Float32).unwrap(),
        (Vec::new(), DType::Float32)
    );
    assert!(
        source_error(
            atomic_cas_abstract_eval(&[], &[], DType::Float32, &[], DType::Int32).unwrap_err()
        )
        .message()
        .contains("cmp and val must have identical dtypes and shapes")
    );
    assert!(
        source_error(
            atomic_cas_abstract_eval(&[2], &[], DType::Float32, &[], DType::Float32).unwrap_err()
        )
        .message()
        .contains("ref must be scalar.")
    );
    assert!(
        source_error(
            atomic_cas_abstract_eval(&[], &[1], DType::Float32, &[1], DType::Float32).unwrap_err()
        )
        .message()
        .contains("cmp must be scalar.")
    );
    // cmp and val must already share a shape, so the val-scalar check is
    // subsumed: a non-scalar val with a matching cmp reports the cmp check.
    assert!(
        source_error(
            atomic_cas_abstract_eval(&[], &[1], DType::Float32, &[1], DType::Float32).unwrap_err()
        )
        .message()
        .contains("cmp must be scalar.")
    );
}

#[test]
fn hints_and_boundaries_behave() {
    let value = Arc::new(NdArrayValue::from_vec_f32(vec![1.0, 2.0])) as CoreIrValue;
    let out = max_contiguous(&value, &[2]).unwrap();
    assert!(Arc::ptr_eq(&value, &out));
    assert!(
        source_error(max_contiguous(&value, &[2, 2]).unwrap_err())
            .message()
            .contains("max_contiguous expects one value per dimension")
    );
    assert!(validate_max_contiguous(2, &[2, 2]).is_ok());
    assert!(validate_approx_tanh_platform(DType::Float64, "rocm").is_ok());
    assert!(
        source_error(validate_approx_tanh_platform(DType::Float64, "cuda").unwrap_err())
            .message()
            .contains("only supported on ROCm")
    );

    // The barrier effect value exists and is a distinct effect.
    let effect = barrier_effect();
    assert!(effect.as_effect().is_instance_of(std::any::TypeId::of::<
        jax::_src::pallas::triton::primitives::BarrierEffect,
    >()));

    assert!(
        source_error(load_store_boundary("load"))
            .message()
            .contains("value-level ref-primitive layer")
    );
}
