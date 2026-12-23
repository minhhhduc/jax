//! Contract checks for `jax._src.state.utils`.

use jax::_src::dtypes::DType;
use jax::_src::state::utils::{eval_bitcast_shape, plan_bitcast, plan_hoist_consts_to_refs};

#[test]
fn bitcast_shape_and_plan_preserve_source_boundaries() {
    assert_eq!(
        eval_bitcast_shape(&[4, 8], DType::Float32, DType::Int16).unwrap(),
        [8, 8]
    );
    assert_eq!(
        plan_bitcast(&[4, 8], DType::Float32, DType::Float64)
            .unwrap()
            .reshape_ratio,
        Some(2)
    );
    assert!(eval_bitcast_shape(&[4], DType::Float32, DType::Int16).is_err());
    assert!(eval_bitcast_shape(&[3, 8], DType::Float32, DType::Float64).is_err());
}

#[test]
fn hoist_plan_inserts_refs_at_the_source_clamped_index() {
    let plan = plan_hoist_consts_to_refs(2, &[false, true], 99);
    assert_eq!(plan.insertion_index, 2);
    assert_eq!(plan.input_count, 4);
    assert_eq!(plan.const_is_ref, [false, true]);
}
