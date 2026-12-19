//! Source-verified tests for `pallas/cost_estimate.py` and `mosaic/interpret/thread_map.py`.

use std::sync::atomic::{AtomicI32, Ordering};

use jax::_src::pallas::cost_estimate::{
    binary_cost_rule, dot_general_cost_rule, estimate_primitive_cost, integer_pow_cost_rule,
    unary_cost_rule,
};
use jax::_src::pallas::mosaic::interpret::thread_map::{
    thread_map, NESTED_TOKEN_VALUE, TOP_LEVEL_TOKEN_VALUE,
};

#[test]
fn cost_estimate_rules_match_upstream_formulas() {
    assert_eq!(binary_cost_rule(&[2, 3]).flops, 6);
    assert_eq!(unary_cost_rule(&[4, 5], false).flops, 20);
    assert_eq!(unary_cost_rule(&[4, 5], true).transcendentals, 20);

    // y=0,1 -> 0; y=5 (0b101) -> highest_bit=2, bit_count=2 -> 4; y=-5 -> 5
    assert_eq!(integer_pow_cost_rule(&[10], 0).flops, 0);
    assert_eq!(integer_pow_cost_rule(&[10], 1).flops, 0);
    assert_eq!(integer_pow_cost_rule(&[10], 5).flops, 40);
    assert_eq!(integer_pow_cost_rule(&[10], -5).flops, 50);

    // Batched matmul: (B=2, M=3, K=4) x (B=2, K=4, N=5) -> 2 * 2 * 3 * 4 * 5 = 240
    let dot = dot_general_cost_rule(&[2, 3, 4], &[2, 4, 5], &[2], &[1], &[0], &[0]);
    assert_eq!(dot.flops, 240);

    assert_eq!(
        estimate_primitive_cost("exp", &[&[8]], &[&[8]])
            .unwrap()
            .transcendentals,
        8
    );
    assert_eq!(
        estimate_primitive_cost("add", &[&[8], &[8]], &[&[8]])
            .unwrap()
            .flops,
        8
    );
}

#[test]
fn thread_map_inline_and_concurrent_execution() {
    let seen = AtomicI32::new(0);
    let tok = thread_map(1, TOP_LEVEL_TOKEN_VALUE, |id, t| -> Result<(), &'static str> {
        assert_eq!(id, 0);
        assert_eq!(t, TOP_LEVEL_TOKEN_VALUE);
        seen.fetch_add(1, Ordering::SeqCst);
        Ok(())
    })
    .unwrap();
    assert_eq!(tok, TOP_LEVEL_TOKEN_VALUE);
    assert_eq!(seen.load(Ordering::SeqCst), 1);

    let sum = AtomicI32::new(0);
    let tok2 = thread_map(4, TOP_LEVEL_TOKEN_VALUE, |id, t| -> Result<(), &'static str> {
        assert_eq!(t, NESTED_TOKEN_VALUE);
        sum.fetch_add(id, Ordering::SeqCst);
        Ok(())
    })
    .unwrap();
    assert_eq!(tok2, TOP_LEVEL_TOKEN_VALUE);
    assert_eq!(sum.load(Ordering::SeqCst), 0 + 1 + 2 + 3);

    let err = thread_map(3, 99, |id, _| {
        if id == 1 { Err("boom") } else { Ok(()) }
    });
    assert_eq!(err, Err("boom"));
}
