use std::sync::{Arc, Mutex};

use jax::_src::core::{SourceError, SourceErrorClass};
use jax::_src::mesh_utils::{_canonicalize_axis_sizes, AxisSizeItem, AxisSizeItemError};
use num_bigint::BigInt;

#[test]
fn canonicalizes_python_int_families_without_narrowing() {
    assert_eq!(
        _canonicalize_axis_sizes(vec![true, false]).unwrap(),
        Some(vec![BigInt::from(1_u8), BigInt::from(0_u8)])
    );
    let huge: BigInt = BigInt::from(1_u8) << 130;
    assert_eq!(
        _canonicalize_axis_sizes(vec![huge.clone(), BigInt::from(-3_i8)]).unwrap(),
        Some(vec![huge, BigInt::from(-3_i8)])
    );
    assert_eq!(
        _canonicalize_axis_sizes(vec![1.9_f64, -1.9_f64]).unwrap(),
        Some(vec![BigInt::from(1_i8), BigInt::from(-1_i8)])
    );
    assert_eq!(
        _canonicalize_axis_sizes(vec![2.0_f32]).unwrap(),
        Some(vec![BigInt::from(2_i8)])
    );
    assert_eq!(
        _canonicalize_axis_sizes(vec!["  +1_234  ".to_owned(), "١٢٣".to_owned()]).unwrap(),
        Some(vec![BigInt::from(1234_u16), BigInt::from(123_u16)])
    );
    assert_eq!(
        _canonicalize_axis_sizes(vec!["\u{00a0}١٢٣\u{2003}".to_owned()]).unwrap(),
        Some(vec![BigInt::from(123_u16)])
    );
    let four_thousand_three_hundred = "١_٢".repeat(2150);
    assert!(
        _canonicalize_axis_sizes(vec![four_thousand_three_hundred])
            .unwrap()
            .is_some()
    );
    let four_thousand_three_hundred_one = format!("{}_٣", "١_٢".repeat(2150));
    assert_eq!(
        _canonicalize_axis_sizes(vec![four_thousand_three_hundred_one]).unwrap(),
        None
    );
}

#[test]
fn conversion_failures_return_none_and_short_circuit() {
    let calls = Arc::new(Mutex::new(0_u8));
    #[derive(Clone)]
    struct Failing {
        calls: Arc<Mutex<u8>>,
    }
    impl AxisSizeItem for Failing {
        fn into_axis_size(self) -> Result<BigInt, AxisSizeItemError> {
            *self.calls.lock().unwrap() += 1;
            Err(AxisSizeItemError::conversion(SourceError::new(
                SourceErrorClass::TypeError,
                "custom int failed",
            )))
        }
    }

    let result = _canonicalize_axis_sizes(vec![
        Failing {
            calls: Arc::clone(&calls),
        },
        Failing {
            calls: Arc::clone(&calls),
        },
    ])
    .unwrap();
    assert_eq!(result, None);
    assert_eq!(*calls.lock().unwrap(), 1);
}

#[test]
fn iterator_failures_propagate_outside_conversion_catch() {
    let error = SourceError::new(SourceErrorClass::ProviderError, "axis iterator failed");
    let result = _canonicalize_axis_sizes(vec![Ok(1_usize), Err(error), Ok(3_usize)]);
    let error = result.unwrap_err();
    assert_eq!(error.class, SourceErrorClass::ProviderError);
    assert_eq!(error.message, "axis iterator failed");
}

#[test]
fn invalid_strings_and_nonfinite_floats_return_none() {
    assert_eq!(
        _canonicalize_axis_sizes(vec!["1__0".to_owned()]).unwrap(),
        None
    );
    assert_eq!(_canonicalize_axis_sizes(vec![f64::NAN]).unwrap(), None);
    assert_eq!(_canonicalize_axis_sizes(vec![f64::INFINITY]).unwrap(), None);
    assert_eq!(
        _canonicalize_axis_sizes(vec!["\u{001c}123\u{001f}".to_owned()]).unwrap(),
        None
    );
}

#[test]
fn option_none_is_a_conversion_failure_and_stops_the_one_shot_iterator() {
    assert_eq!(
        _canonicalize_axis_sizes(vec![Some(7_i32)]).unwrap(),
        Some(vec![BigInt::from(7_i32)])
    );

    struct OneShot {
        values: std::vec::IntoIter<Option<i32>>,
        consumed: Arc<Mutex<usize>>,
    }
    impl Iterator for OneShot {
        type Item = Option<i32>;

        fn next(&mut self) -> Option<Self::Item> {
            let value = self.values.next()?;
            *self.consumed.lock().unwrap() += 1;
            Some(value)
        }
    }

    let consumed = Arc::new(Mutex::new(0_usize));
    let result = _canonicalize_axis_sizes(OneShot {
        values: vec![Some(7), None, Some(9)].into_iter(),
        consumed: Arc::clone(&consumed),
    });
    assert_eq!(result.unwrap(), None);
    assert_eq!(*consumed.lock().unwrap(), 2);
}

#[test]
fn macros_evaluate_the_iterator_expression_once() {
    let calls = Arc::new(Mutex::new(0_u8));
    let direct = jax::_canonicalize_axis_sizes!({
        *calls.lock().unwrap() += 1;
        vec![1_usize, 2]
    })
    .unwrap();
    let facade = jax::macros::_src::mesh_utils::_canonicalize_axis_sizes!({
        *calls.lock().unwrap() += 1;
        vec![3_usize]
    })
    .unwrap();
    assert_eq!(direct, Some(vec![BigInt::from(1_u8), BigInt::from(2_u8)]));
    assert_eq!(facade, Some(vec![BigInt::from(3_u8)]));
    assert_eq!(*calls.lock().unwrap(), 2);
}
