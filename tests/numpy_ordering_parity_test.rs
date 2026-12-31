//! Ordering, membership and unique metadata from JAX 0.12.1.
use jax::Array;
use jax::_src::{
    array::PjrtElement,
    core::{CoreIrError, CoreIrValue, SourceErrorClass::*},
    numpy::{lax_numpy as np, setops as set, sorting as sort, window_functions as w},
};
use ndarray::{ArrayD, IxDyn};
use num_complex::Complex32 as C;
fn put<T: PjrtElement>(v: &[T], shape: &[usize]) -> CoreIrValue {
    let host = ArrayD::from_shape_vec(IxDyn(shape), v.to_vec()).unwrap();
    np::asarray(jax::device_put_default(host.view()).unwrap()).unwrap()
}
fn ints(v: &[i32]) -> CoreIrValue {
    np::asarray(v).unwrap()
}
fn complex(im: &[f32]) -> CoreIrValue {
    let values: Vec<C> = im.iter().map(|&i| C::new(1., i)).collect();
    put(&values, &[values.len()])
}
fn vals<T: PjrtElement>(x: &CoreIrValue) -> Vec<T> {
    Array::from_core(x.clone())
        .unwrap()
        .to_host::<T>()
        .unwrap()
        .iter()
        .copied()
        .collect()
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
        assert_eq!(vals::<i32>(&result), v);
    }
}
#[test]
fn searchsorted_rank_before_side() {
    let x = put(&[1_i32, 2], &[2, 1]);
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
        assert_eq!(vals::<i32>(&sort::searchsorted(&x, &qs, side, None).unwrap()), v);
    }
}
#[test]
fn stable_descending_argsort_preserves_ties() {
    let x = put(&[2_i32, 1, 2, 1], &[2, 2]);
    assert_eq!(vals::<i32>(&sort::argsort(&x, None, true, true).unwrap()), vec![0, 2, 1, 3]);
}
#[test]
fn sort_nan_last_and_first() {
    let x = np::asarray(&[1.0_f32, f32::NAN, -1.][..]).unwrap();
    for descending in [false, true] {
        let mut v = vals::<f32>(&sort::sort(&x, Some(-1), true, descending).unwrap());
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
        assert_eq!(vals::<i32>(&sort::lexsort(&keys, -1, batch).unwrap()), vec![2, 0, 1, 3]);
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
    let x = put(&[3_i32, 1, 3, 2], &[2, 2]);
    let out = set::unique(&x, true, true, true, None, true, None, None).unwrap();
    assert_eq!(vals::<i32>(&out.values), vec![1, 2, 3]);
    assert_eq!(vals::<i32>(&out.indices.unwrap()), vec![1, 3, 0]);
    assert_eq!(vals::<i32>(&out.counts.unwrap()), vec![1, 1, 2]);
    let inv = out.inverse.unwrap();
    assert_eq!(Array::from_core(inv.clone()).unwrap().shape(), &[2, 2]);
    assert_eq!(vals::<i32>(&inv), vec![2, 0, 2, 1]);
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
    assert_eq!(vals::<i32>(&out.values), vec![1, 3, 1, 1]);
    assert_eq!(vals::<i32>(&out.indices.unwrap()), vec![1, 0, 1, 1]);
    assert_eq!(vals::<i32>(&out.counts.unwrap()), vec![1, 2, 0, 0]);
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
    assert_eq!(vals::<i32>(&out.values), vec![1, 2]);
    assert_eq!(vals::<i32>(&out.inverse.unwrap()), vec![2, 0, 2, 1]);
    assert_eq!(vals::<i32>(&out.counts.unwrap()), vec![1, 1]);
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
        Some(&np::scalar_i32_val(9).unwrap()),
    )
    .unwrap();
    assert_eq!(vals::<i32>(&out.values), vec![9, 9]);
    for attr in [out.inverse, out.indices, out.counts] {
        assert_eq!(vals::<i32>(&attr.unwrap()), Vec::<i32>::new());
    }
}
#[test]
fn complex_membership_uses_both_parts() {
    for (invert, v) in [(false, vec![false, true]), (true, vec![true, false])] {
        assert_eq!(
            vals::<bool>(&set::isin(&complex(&[0., 1.]), &complex(&[1.]), invert).unwrap()),
            v
        );
    }
}
#[test]
fn complex_intersection() {
    assert_eq!(
        vals::<C>(&set::intersect1d(&complex(&[1., 2.]), &complex(&[2., 3.])).unwrap()),
        vals::<C>(&complex(&[2.]))
    );
}
#[test]
fn complex_difference() {
    assert_eq!(
        vals::<C>(&set::setdiff1d(&complex(&[1., 2.]), &complex(&[2., 3.])).unwrap()),
        vals::<C>(&complex(&[1.]))
    );
}
#[test]
fn complex_symmetric_difference() {
    assert_eq!(
        vals::<C>(&set::setxor1d(&complex(&[1., 2.]), &complex(&[2., 3.])).unwrap()),
        vals::<C>(&complex(&[1., 3.]))
    );
}
#[test]
fn set_difference_preserves_first_dtype() {
    let y = np::asarray(&[2.0_f32][..]).unwrap();
    assert_eq!(vals::<i32>(&set::setdiff1d(&ints(&[1, 2, 3]), &y).unwrap()), vec![1, 3]);
}
#[test]
fn symmetric_windows() {
    for f in [w::hamming, w::hanning, w::blackman, w::bartlett, |n| {
        w::kaiser(n, 4.)
    }] {
        for n in 0..=32 {
            let v = vals::<f32>(&f(n).unwrap());
            assert_eq!(v.len(), n as usize);
            assert!(v.iter().eq(v.iter().rev()));
            if n % 2 == 1 {
                assert!((v[n as usize / 2] - 1.).abs() < 1e-6);
            }
        }
    }
}
