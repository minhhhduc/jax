//! Ordering, membership and unique metadata from JAX 0.12.1.
use jax::_src::{
    core::{CoreIrError, CoreIrValue, SourceErrorClass::*},
    ndarray_host::{NdArrayValue, NdArrayStorage as S},
    numpy::{lax_numpy as np, setops as set, sorting as sort, window_functions as w},
};
use jax::Array;
use num_complex::Complex32 as C;
use std::sync::Arc;
fn ints(v: &[i32]) -> CoreIrValue {
    np::array_from_i32(v, &[v.len()]).unwrap()
}
fn complex(im: &[f32]) -> CoreIrValue {
    Arc::new(NdArrayValue::from_vec_c64(
        im.iter().map(|&i| C::new(1., i)).collect(),
    ))
}
fn data(x: &CoreIrValue) -> S {
    Array::from_core(x.clone()).unwrap().to_host().unwrap().storage().clone()
}
#[track_caller]
fn diagnostic(
    result: Result<CoreIrValue, CoreIrError>,
    class: jax::_src::core::SourceErrorClass,
    msg: &str,
) {
    let CoreIrError::Source(e) = result.unwrap_err() else {
        panic!("expected a source error")
    };
    assert_eq!(e.class, class);
    assert_eq!(e.message, msg);
}
#[test]
fn searchsorted_returns_sorted_positions() {
    let x = ints(&[30, 10, 20]);
    let sorter = ints(&[1, 2, 0]);
    for (side, v) in [("left", vec![0, 1, 2, 3]), ("right", vec![1, 2, 3, 3])] {
        let result = sort::searchsorted(&x, &ints(&[10, 20, 30, 40]), side, Some(&sorter)).unwrap();
        assert_eq!(data(&result), S::I32(v));
    }
}
#[test]
fn searchsorted_rank_before_side() {
    let x = np::array_from_i32(&[1, 2], &[2, 1]).unwrap();
    diagnostic(
        sort::searchsorted(&x, &ints(&[0]), "bad", None),
        ValueError,
        "a should be 1-dimensional",
    );
}
#[test]
fn searchsorted_invalid_side() {
    diagnostic(
        sort::searchsorted(&ints(&[1]), &ints(&[0]), "bad", None),
        ValueError,
        "invalid argument side='bad', expected 'left' or 'right'",
    );
}
#[test]
fn searchsorted_duplicate_runs() {
    let x = ints(&[1, 2, 2, 4]);
    let qs = ints(&[0, 1, 2, 3, 4, 5]);
    for (side, v) in [
        ("left", vec![0, 0, 1, 3, 3, 4]),
        ("right", vec![0, 1, 3, 3, 4, 4]),
    ] {
        assert_eq!(
            data(&sort::searchsorted(&x, &qs, side, None).unwrap()),
            S::I32(v)
        );
    }
}
#[test]
fn stable_descending_argsort_preserves_ties() {
    let x = np::array_from_i32(&[2, 1, 2, 1], &[2, 2]).unwrap();
    assert_eq!(
        data(&sort::argsort(&x, None, true, true).unwrap()),
        S::I32(vec![0, 2, 1, 3])
    );
}
#[test]
fn sort_nan_last_and_first() {
    let x = np::array_from_f32(&[1., f32::NAN, -1.], &[3]).unwrap();
    for descending in [false, true] {
        let S::F32(mut v) = data(&sort::sort(&x, Some(-1), true, descending).unwrap()) else {
            panic!("expected float32")
        };
        if descending {
            v.reverse();
        }
        assert_eq!(v[..2], [-1., 1.]);
        assert!(v[2].is_nan());
    }
}
#[test]
fn lexsort_last_key_primary_across_batches() {
    let keys = [ints(&[2, 1, 0, 1]), ints(&[0, 1, 0, 1])];
    for batch in [1, 2, 16] {
        assert_eq!(
            data(&sort::lexsort(&keys, -1, batch).unwrap()),
            S::I32(vec![2, 0, 1, 3])
        );
    }
}
#[test]
fn lexsort_validates_batch_size_first() {
    diagnostic(
        sort::lexsort(&[], -1, 0),
        ValueError,
        "lexsort: batch_size must be positive, got 0",
    );
    diagnostic(
        sort::lexsort(&[], -1, 1),
        TypeError,
        "need sequence of keys with len > 0 in lexsort",
    );
}
#[test]
fn partition_complex() {
    diagnostic(
        sort::partition(&complex(&[1., 2.]), 0, -1),
        NotImplementedError,
        "jnp.partition for complex dtype is not implemented.",
    );
}
#[test]
fn argpartition_complex() {
    diagnostic(
        sort::argpartition(&complex(&[1., 2.]), 0, -1),
        NotImplementedError,
        "jnp.argpartition for complex dtype is not implemented.",
    );
}
#[test]
fn unique_inverse_restores_input_shape() {
    let x = np::array_from_i32(&[3, 1, 3, 2], &[2, 2]).unwrap();
    let out = set::unique(&x, true, true, true, None, true, None, None).unwrap();
    assert_eq!(data(&out.values), S::I32(vec![1, 2, 3]));
    assert_eq!(data(&out.indices.unwrap()), S::I32(vec![1, 3, 0]));
    assert_eq!(data(&out.counts.unwrap()), S::I32(vec![1, 1, 2]));
    let inv = out.inverse.unwrap();
    assert_eq!(Array::from_core(inv.clone()).unwrap().to_host().unwrap().shape(), &[2, 2]);
    assert_eq!(data(&inv), S::I32(vec![2, 0, 2, 1]));
}
#[test]
fn unique_padding_uses_first_sorted_index() {
    let out = set::unique(
        &ints(&[3, 1, 3]),
        true,
        true,
        true,
        None,
        true,
        Some(4),
        None,
    )
    .unwrap();
    assert_eq!(data(&out.values), S::I32(vec![1, 3, 1, 1]));
    assert_eq!(data(&out.indices.unwrap()), S::I32(vec![1, 0, 1, 1]));
    assert_eq!(data(&out.counts.unwrap()), S::I32(vec![1, 2, 0, 0]));
}
#[test]
fn unique_truncation_preserves_full_inverse() {
    let out = set::unique(
        &ints(&[3, 1, 3, 2]),
        true,
        true,
        true,
        None,
        true,
        Some(2),
        None,
    )
    .unwrap();
    assert_eq!(data(&out.values), S::I32(vec![1, 2]));
    assert_eq!(data(&out.inverse.unwrap()), S::I32(vec![2, 0, 2, 1]));
    assert_eq!(data(&out.counts.unwrap()), S::I32(vec![1, 1]));
}
#[test]
fn unique_empty_with_fill_keeps_auxiliaries_empty() {
    let out = set::unique(
        &ints(&[]),
        true,
        true,
        true,
        None,
        true,
        Some(2),
        Some(&np::scalar_i32_val(9)),
    )
    .unwrap();
    assert_eq!(data(&out.values), S::I32(vec![9, 9]));
    for attr in [out.inverse, out.indices, out.counts] {
        assert_eq!(data(&attr.unwrap()), S::I32(vec![]));
    }
}
#[test]
fn complex_membership_uses_both_parts() {
    for (invert, v) in [(false, vec![false, true]), (true, vec![true, false])] {
        assert_eq!(
            data(&set::isin(&complex(&[0., 1.]), &complex(&[1.]), invert).unwrap()),
            S::Bool(v)
        );
    }
}
#[test]
fn complex_intersection() {
    assert_eq!(
        data(&set::intersect1d(&complex(&[1., 2.]), &complex(&[2., 3.])).unwrap()),
        data(&complex(&[2.]))
    );
}
#[test]
fn complex_difference() {
    assert_eq!(
        data(&set::setdiff1d(&complex(&[1., 2.]), &complex(&[2., 3.])).unwrap()),
        data(&complex(&[1.]))
    );
}
#[test]
fn complex_symmetric_difference() {
    assert_eq!(
        data(&set::setxor1d(&complex(&[1., 2.]), &complex(&[2., 3.])).unwrap()),
        data(&complex(&[1., 3.]))
    );
}
#[test]
fn set_difference_preserves_first_dtype() {
    let y = np::array_from_f32(&[2.], &[1]).unwrap();
    assert_eq!(
        data(&set::setdiff1d(&ints(&[1, 2, 3]), &y).unwrap()),
        S::I32(vec![1, 3])
    );
}
#[test]
fn symmetric_windows() {
    for f in [w::hamming, w::hanning, w::blackman, w::bartlett, |n| {
        w::kaiser(n, 4.)
    }] {
        for n in 0..=32 {
            let S::F32(v) = data(&f(n).unwrap()) else {
                panic!("expected float32")
            };
            assert_eq!(v.len(), n as usize);
            assert!(v.iter().eq(v.iter().rev()));
            if n % 2 == 1 {
                assert!((v[n as usize / 2] - 1.).abs() < 1e-6);
            }
        }
    }
}
