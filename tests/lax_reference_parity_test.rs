//! Golden cases for jax/_src/lax_reference.py, including NumPy slicing semantics.
use jax::_src::{
    ndarray_host::{NdArrayValue as A, NdArrayScalar, NdArrayStorage as S},
    lax_reference as lax,
};
const INF: f64 = f64::INFINITY;
use std::f64::consts::LN_2;
fn floats(xs: &[f64]) -> A {
    A::from_vec_f64(xs.to_vec())
}
#[track_caller]
fn exact(y: A, expected: &[f64]) {
    let S::F64(v) = y.storage() else {
        panic!("expected float64")
    };
    assert_eq!(v.len(), expected.len());
    for (&x, &e) in v.iter().zip(expected) {
        assert!(
            x.to_bits() == e.to_bits() || x.is_nan() && e.is_nan(),
            "{x:?} != {e:?}"
        );
    }
}
#[test]
fn predecessor_of_f32_half_rounds_to_zero() {
    let x = f32::from_bits(0.5f32.to_bits() - 1);
    assert_eq!(
        lax::round(&A::from_vec_f32(vec![-x, x, -0.5, 0.5]))
            .unwrap()
            .storage(),
        &S::F32(vec![0., 0., -1., 1.])
    );
}
#[test]
fn nextafter_zero_and_infinity() {
    let x = floats(&[-0., 0., 0., -INF, INF]);
    let y = floats(&[0., -0., -1., 0., 0.]);
    exact(
        lax::nextafter(&x, &y).unwrap(),
        &[0., -0., -f64::from_bits(1), f64::MIN, f64::MAX],
    );
}
#[test]
fn sinpi_signed_zero() {
    exact(
        lax::sinpi(&floats(&[-1., -0., 0., 1.])).unwrap(),
        &[-0., -0., 0., 0.],
    );
}
#[test]
fn cospi_half_integers() {
    exact(
        lax::cospi(&floats(&[-1.5, -0.5, 0.5, 1.5])).unwrap(),
        &[0.; 4],
    );
}
#[test]
fn tanpi_poles() {
    exact(
        lax::tanpi(&floats(&[-1.5, -1., -0.5, 0.5, 1., 1.5])).unwrap(),
        &[INF, 0., -INF, INF, -0., -INF],
    );
}
#[test]
fn tanpi_quarters() {
    exact(
        lax::tanpi(&floats(&[0.25, 0.75, 1.25, 1.75])).unwrap(),
        &[1., -1., 1., -1.],
    );
}
#[test]
fn atan2pi_signed_axes_and_infinities() {
    exact(
        lax::atan2pi(
            &floats(&[0., -0., INF, -INF]),
            &floats(&[-0., -0., -INF, INF]),
        )
        .unwrap(),
        &[1., -1., 0.75, -0.25],
    );
}
#[test]
fn tiny_exp2m1_preserves_first_order_term() {
    let x = 2f64.powi(-60);
    exact(
        lax::exp2m1(&floats(&[x, -x])).unwrap(),
        &[x * LN_2, -x * LN_2],
    );
}
#[test]
fn tiny_log2p1_preserves_first_order_term() {
    let x = 2f64.powi(-60);
    exact(
        lax::log2p1(&floats(&[x, -x])).unwrap(),
        &[x / LN_2, -x / LN_2],
    );
}
#[test]
fn fma_rounds_only_once() {
    let d = 2f64.powi(-28);
    exact(
        lax::fma(&floats(&[1. + d]), &floats(&[1. - d]), &floats(&[-1.])).unwrap(),
        &[-d * d],
    );
}
#[test]
fn maximum_propagates_nan_from_either_operand() {
    exact(
        lax::max(&floats(&[f64::NAN, 1.]), &floats(&[1., f64::NAN])).unwrap(),
        &[f64::NAN; 2],
    );
}
#[test]
fn minimum_propagates_nan_from_either_operand() {
    exact(
        lax::min(&floats(&[f64::NAN, 1.]), &floats(&[1., f64::NAN])).unwrap(),
        &[f64::NAN; 2],
    );
}
#[test]
fn dynamic_slice_negative_start() {
    exact(
        lax::dynamic_slice(&floats(&[1., 2., 3., 4.]), &[-3], &[2]).unwrap(),
        &[2., 3.],
    );
}
#[test]
fn dynamic_slice_truncated_end_zero_fills() {
    exact(
        lax::dynamic_slice(&floats(&[1., 2., 3., 4.]), &[3], &[2]).unwrap(),
        &[4., 0.],
    );
}
#[test]
fn dynamic_update_negative_start() {
    let x = floats(&[1., 2., 3., 4.]);
    exact(
        lax::dynamic_update_slice(&x, &floats(&[8., 9.]), &[-3]).unwrap(),
        &[1., 8., 9., 4.],
    );
    exact(x, &[1., 2., 3., 4.]);
}
#[test]
fn pad_crops_after_inserting_interior() {
    exact(
        lax::pad(&floats(&[1., 2., 3.]), NdArrayScalar::F64(-1.), &[(-1, 1, 1)]).unwrap(),
        &[-1., 2., -1., 3., -1.],
    );
}
#[test]
fn top_k_stable_ties_have_int32_indices() {
    let (y, i) = lax::top_k(&floats(&[3., 1., 3., 3.]), 2, -1, true).unwrap();
    exact(y, &[3., 3.]);
    assert_eq!(i.storage(), &S::I32(vec![0, 2]));
}
#[test]
fn top_k_nan_and_infinity() {
    let (y, _) = lax::top_k(&floats(&[1., f64::NAN, INF]), 2, -1, true).unwrap();
    exact(y, &[f64::NAN, INF]);
}
#[test]
fn population_count_all_bytes() {
    let x = A::from_vec_u8((0..=255).collect());
    assert_eq!(
        lax::population_count(&x).unwrap().storage(),
        &S::U8((0u8..=255).map(|v| v.count_ones() as u8).collect())
    );
}
#[test]
fn signed_population_count_extends_to_int32_before_counting() {
    // The reference promotes signed inputs narrower than 32 bits before its unsigned view.
    let x = A::from_vec_i8(vec![-1, -128, 0, 127]);
    assert_eq!(
        lax::population_count(&x).unwrap().storage(),
        &S::I8(vec![32, 25, 0, 7])
    );
}
#[test]
fn clz_all_bytes() {
    let x = A::from_vec_u8((0..=255).collect());
    assert_eq!(
        lax::clz(&x).unwrap().storage(),
        &S::U8((0u8..=255).map(|v| v.leading_zeros() as u8).collect())
    );
}
#[test]
fn signed_high_product_all_byte_pairs() {
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    let mut high = Vec::new();
    for x in i8::MIN..=i8::MAX {
        for y in i8::MIN..=i8::MAX {
            xs.push(x);
            ys.push(y);
            high.push(((i16::from(x) * i16::from(y)) >> 8) as i8);
        }
    }
    let actual = lax::mulhi(&A::from_vec_i8(xs), &A::from_vec_i8(ys)).unwrap();
    let S::I8(v) = actual.storage() else {
        panic!("expected int8")
    };
    assert_eq!(v.len(), high.len());
    for (i, (&x, e)) in v.iter().zip(high).enumerate() {
        assert_eq!(x, e, "pair {i}");
    }
}

mod control_flow {
    use jax::_src::lax::control_flow::{
        conditionals::{cond, switch},
        loops::{fori_loop, scan, while_loop},
    };
    #[test]
    fn switch_clamps() {
        let branches: [fn(i32) -> i32; 3] = [|x| x + 1, |x| x + 2, |x| x + 3];
        for (i, y) in [(-1, 1), (0, 1), (1, 2), (2, 3), (3, 3)] {
            assert_eq!(switch(i, &branches, 0), Ok(y));
        }
    }
    #[cfg(target_pointer_width = "64")]
    #[test]
    fn switch_converts_int64_index_before_clamp() {
        let branches: [fn(i32) -> i32; 2] = [|_| 1, |_| 2];
        // With x64 enabled, switch still explicitly converts the index to int32.
        assert_eq!(switch(i32::MAX as isize + 1, &branches, 0), Ok(1));
    }
    #[test]
    fn conditional_selects_branch() {
        for pred in [true, false] {
            assert_eq!(
                cond(pred, |x| x + 3, |x| x - 3, 4),
                if pred { 7 } else { 1 }
            );
        }
    }
    #[test]
    fn loops_signed_bounds_and_carry_order() {
        for lo in -4..=4 {
            for hi in -4..=4 {
                let expected: Vec<_> = (lo..hi).collect();
                let step = |i, mut v: Vec<isize>| {
                    v.push(i);
                    v
                };
                assert_eq!(fori_loop(lo, hi, step, vec![]), expected);
                let (_, out) =
                    while_loop(|(i, _)| *i < hi, |(i, v)| (i + 1, step(i, v)), (lo, vec![]));
                assert_eq!(out, expected);
                let (end, prefixes) = scan(|carry, i| (carry + i, carry), 1, lo..hi);
                assert_eq!(end, 1 + expected.iter().sum::<isize>());
                assert_eq!(
                    prefixes,
                    (lo..hi)
                        .map(|i| 1 + (lo..i).sum::<isize>())
                        .collect::<Vec<_>>()
                );
            }
        }
    }
}
