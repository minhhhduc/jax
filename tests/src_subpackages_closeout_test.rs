//! Tests for `_src/{lax/control_flow, lib/mlir, tpu/linalg, third_party/scipy}`.

use jax::_src::lax::control_flow::conditionals::{cond, switch};
use jax::_src::lax::control_flow::loops::{fori_loop, scan, while_loop};
use jax::_src::lax::control_flow::solves::custom_linear_solve;
use jax::_src::tpu::linalg::stack::stack_flat;

#[test]
fn control_flow_and_subpackage_reexports_work() {
    assert_eq!(cond(true, |x| x + 1, |x| x - 1, 5), 6);
    assert_eq!(cond(false, |x| x + 1, |x| x - 1, 5), 4);

    let branches: [fn(i32) -> i32; 2] = [|x| x * 2, |x| x * 3];
    assert_eq!(switch(-1, &branches, 4).unwrap(), 8);
    assert_eq!(switch(99, &branches, 4).unwrap(), 12);

    assert_eq!(fori_loop(0, 5, |i, acc| acc + i, 0), 10);
    assert_eq!(while_loop(|&x| x < 16, |x| x * 2, 1), 16);

    let (carry, ys) = scan(|c, x| (c + x, c + x), 0, [1, 2, 3, 4]);
    assert_eq!(carry, 10);
    assert_eq!(ys, vec![1, 3, 6, 10]);

    assert_eq!(custom_linear_solve(|b| b * 2.0, 3.0), 6.0);
    assert_eq!(stack_flat(&[&[1.0, 2.0], &[3.0]]), vec![1.0, 2.0, 3.0]);
    assert_eq!(
        jax::_src::lib::mlir::dialects::stablehlo::DIALECT_NAMESPACE,
        "stablehlo"
    );
}
