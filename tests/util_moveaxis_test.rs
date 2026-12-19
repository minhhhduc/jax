use std::cell::{Cell, RefCell};
use std::rc::Rc;

use jax::_src::core::{SourceError, SourceErrorClass};
use jax::_src::util::{
    AxisError, AxisSequence, IndexProtocol, MoveAxisArray, MoveAxisEquality, MoveAxisEqualityInput,
    MoveAxisInput, moveaxis,
};
use num_bigint::BigInt;

#[derive(Debug)]
struct Array {
    ndim: BigInt,
    numpy_ndim: Result<BigInt, (SourceErrorClass, String)>,
    events: Rc<RefCell<Vec<String>>>,
    permutation: Option<Vec<BigInt>>,
    transpose_error: Option<SourceError>,
}

impl MoveAxisArray for Array {
    fn source_ndim(&self) -> Result<BigInt, SourceError> {
        self.events.borrow_mut().push("ndim".to_owned());
        Ok(self.ndim.clone())
    }

    fn source_numpy_ndim(&self) -> Result<BigInt, SourceError> {
        self.events.borrow_mut().push("numpy_ndim".to_owned());
        match &self.numpy_ndim {
            Ok(value) => Ok(value.clone()),
            Err((class, message)) => Err(SourceError::new(*class, message.clone())),
        }
    }

    fn source_transpose(mut self, permutation: &[BigInt]) -> Result<Self, SourceError> {
        self.events
            .borrow_mut()
            .push(format!("transpose:{permutation:?}"));
        if let Some(error) = self.transpose_error {
            return Err(error);
        }
        self.permutation = Some(permutation.to_vec());
        Ok(self)
    }
}

fn array(events: &Rc<RefCell<Vec<String>>>) -> Array {
    Array {
        ndim: BigInt::from(3),
        numpy_ndim: Ok(BigInt::from(3)),
        events: Rc::clone(events),
        permutation: None,
        transpose_error: None,
    }
}

struct TestEquality;

static TEST_EQUALITY: TestEquality = TestEquality;

impl MoveAxisEquality for TestEquality {
    fn equal(
        &self,
        left: MoveAxisEqualityInput<'_>,
        right: MoveAxisEqualityInput<'_>,
    ) -> Result<bool, SourceError> {
        match (left, right) {
            (MoveAxisEqualityInput::Scalar(left), MoveAxisEqualityInput::Scalar(right)) => {
                Ok(left.source_index()? == right.source_index()?)
            }
            (
                MoveAxisEqualityInput::Sequence {
                    values: left,
                    kind: left_kind,
                },
                MoveAxisEqualityInput::Sequence {
                    values: right,
                    kind: right_kind,
                },
            ) => {
                if left_kind != right_kind {
                    return Ok(false);
                }
                let mut left_values = Vec::new();
                left.visit_indices(&mut |value| {
                    left_values.push(value.source_index().map_err(AxisError::Source)?);
                    Ok(())
                })
                .map_err(|error| match error {
                    AxisError::Source(error) => error,
                    AxisError::ValueError { message }
                    | AxisError::OverflowError { message }
                    | AxisError::MemoryError { message } => {
                        SourceError::new(SourceErrorClass::RuntimeError, message)
                    }
                })?;
                let mut right_values = Vec::new();
                right
                    .visit_indices(&mut |value| {
                        right_values.push(value.source_index().map_err(AxisError::Source)?);
                        Ok(())
                    })
                    .map_err(|error| match error {
                        AxisError::Source(error) => error,
                        AxisError::ValueError { message }
                        | AxisError::OverflowError { message }
                        | AxisError::MemoryError { message } => {
                            SourceError::new(SourceErrorClass::RuntimeError, message)
                        }
                    })?;
                Ok(left_values == right_values)
            }
            _ => Ok(false),
        }
    }
}

#[test]
fn scalar_moveaxis_preserves_source_order_and_transpose_permutation() {
    let events = Rc::new(RefCell::new(Vec::new()));
    let result = moveaxis(
        array(&events),
        MoveAxisInput::scalar(&0_i32, &TEST_EQUALITY),
        MoveAxisInput::scalar(&2_i32, &TEST_EQUALITY),
    )
    .unwrap();

    assert_eq!(result.permutation, Some(vec![1.into(), 2.into(), 0.into()]));
    assert_eq!(
        &*events.borrow(),
        &["ndim", "ndim", "numpy_ndim", "transpose:[1, 2, 0]"]
    );
}

#[test]
fn sequence_axes_read_ndim_per_axis_and_sort_zip_pairs() {
    let events = Rc::new(RefCell::new(Vec::new()));
    let src = vec![0_i32, 2];
    let dst = vec![2_i32, 0];
    let result = moveaxis(
        array(&events),
        MoveAxisInput::sequence(&src, &TEST_EQUALITY),
        MoveAxisInput::sequence(&dst, &TEST_EQUALITY),
    )
    .unwrap();

    assert_eq!(result.permutation, Some(vec![2.into(), 1.into(), 0.into()]));
    assert_eq!(
        events
            .borrow()
            .iter()
            .filter(|event| *event == "ndim")
            .count(),
        4
    );
    assert_eq!(events.borrow().last().unwrap(), "transpose:[2, 1, 0]");
}

#[test]
fn zip_truncation_and_insert_clamping_are_source_defined() {
    let events = Rc::new(RefCell::new(Vec::new()));
    let src = vec![0_i32];
    let dst = vec![1_i32, 2];
    let result = moveaxis(
        array(&events),
        MoveAxisInput::sequence(&src, &TEST_EQUALITY),
        MoveAxisInput::sequence(&dst, &TEST_EQUALITY),
    )
    .unwrap();

    assert_eq!(result.permutation, Some(vec![1.into(), 0.into(), 2.into()]));
}

#[test]
fn equal_axes_return_before_any_array_provider_access() {
    let events = Rc::new(RefCell::new(Vec::new()));
    let result = moveaxis(
        array(&events),
        MoveAxisInput::scalar(&1_i32, &TEST_EQUALITY),
        MoveAxisInput::scalar(&1_i32, &TEST_EQUALITY),
    )
    .unwrap();

    assert!(result.permutation.is_none());
    assert!(events.borrow().is_empty());
}

#[test]
fn numpy_ndim_failure_happens_after_axis_canonicalization() {
    let events = Rc::new(RefCell::new(Vec::new()));
    let mut value = array(&events);
    value.numpy_ndim = Err((
        SourceErrorClass::RuntimeError,
        "numpy ndim failed".to_owned(),
    ));
    let error = moveaxis(
        value,
        MoveAxisInput::scalar(&0_i32, &TEST_EQUALITY),
        MoveAxisInput::scalar(&1_i32, &TEST_EQUALITY),
    )
    .unwrap_err();

    assert_eq!(error.class, SourceErrorClass::RuntimeError);
    assert_eq!(error.message, "numpy ndim failed");
    assert_eq!(&*events.borrow(), &["ndim", "ndim", "numpy_ndim"]);
}

#[test]
fn transpose_provider_error_is_propagated_without_extra_validation() {
    let events = Rc::new(RefCell::new(Vec::new()));
    let mut value = array(&events);
    value.transpose_error = Some(SourceError::new(
        SourceErrorClass::ValueError,
        "transpose failed",
    ));
    let error = moveaxis(
        value,
        MoveAxisInput::scalar(&0_i32, &TEST_EQUALITY),
        MoveAxisInput::scalar(&1_i32, &TEST_EQUALITY),
    )
    .unwrap_err();

    assert_eq!(error.class, SourceErrorClass::ValueError);
    assert_eq!(error.message, "transpose failed");
}

#[test]
fn macro_forwards_once_to_shared_moveaxis_core() {
    let events = Rc::new(RefCell::new(Vec::new()));
    let mut x_calls = 0;
    let mut src_calls = 0;
    let mut dst_calls = 0;
    let result = jax::macros::_src::util::moveaxis!(
        {
            x_calls += 1;
            array(&events)
        },
        {
            src_calls += 1;
            MoveAxisInput::scalar(&0_i32, &TEST_EQUALITY)
        },
        {
            dst_calls += 1;
            MoveAxisInput::scalar(&1_i32, &TEST_EQUALITY)
        },
    )
    .unwrap();

    assert_eq!(result.permutation, Some(vec![1.into(), 0.into(), 2.into()]));
    assert_eq!((x_calls, src_calls, dst_calls), (1, 1, 1));
}

#[derive(Debug)]
struct FailingIndex;

impl IndexProtocol for FailingIndex {
    fn source_index(&self) -> Result<BigInt, SourceError> {
        Err(SourceError::new(
            SourceErrorClass::RuntimeError,
            "index must not be called",
        ))
    }
}

struct EqualityProvider {
    calls: Rc<RefCell<Vec<&'static str>>>,
}

impl MoveAxisEquality for EqualityProvider {
    fn equal(
        &self,
        left: MoveAxisEqualityInput<'_>,
        right: MoveAxisEqualityInput<'_>,
    ) -> Result<bool, SourceError> {
        let label = match (left, right) {
            (MoveAxisEqualityInput::Scalar(_), MoveAxisEqualityInput::Scalar(_)) => "scalar_equal",
            (MoveAxisEqualityInput::Sequence { .. }, MoveAxisEqualityInput::Sequence { .. }) => {
                "sequence_equal"
            }
            _ => "mixed_equal",
        };
        self.calls.borrow_mut().push(label);
        Ok(true)
    }
}

struct VisitProbe {
    visits: Rc<Cell<usize>>,
}

impl AxisSequence for VisitProbe {
    fn visit_indices(
        &self,
        _visit: &mut dyn FnMut(&dyn IndexProtocol) -> Result<(), AxisError>,
    ) -> Result<(), AxisError> {
        self.visits.set(self.visits.get() + 1);
        Ok(())
    }
}

#[test]
fn explicit_scalar_equality_short_circuits_before_index_or_array_access() {
    let events = Rc::new(RefCell::new(Vec::new()));
    let calls = Rc::new(RefCell::new(Vec::new()));
    let equality = EqualityProvider {
        calls: Rc::clone(&calls),
    };
    let result = moveaxis(
        array(&events),
        MoveAxisInput::scalar_with_equality(&FailingIndex, &equality),
        MoveAxisInput::scalar_with_equality(&FailingIndex, &equality),
    );

    assert!(result.is_ok());
    assert_eq!(&*calls.borrow(), &["scalar_equal"]);
    assert!(events.borrow().is_empty());
}

#[test]
fn explicit_sequence_equality_does_not_consume_sequences() {
    let events = Rc::new(RefCell::new(Vec::new()));
    let visits = Rc::new(Cell::new(0));
    let calls = Rc::new(RefCell::new(Vec::new()));
    let equality = EqualityProvider {
        calls: Rc::clone(&calls),
    };
    let left = VisitProbe {
        visits: Rc::clone(&visits),
    };
    let right = VisitProbe {
        visits: Rc::clone(&visits),
    };
    let result = moveaxis(
        array(&events),
        MoveAxisInput::sequence_with_equality(&left, &equality),
        MoveAxisInput::sequence_with_equality(&right, &equality),
    )
    .unwrap();

    assert!(result.permutation.is_none());
    assert_eq!(visits.get(), 0);
    assert_eq!(&*calls.borrow(), &["sequence_equal"]);
}

#[test]
fn explicit_mixed_kind_equality_runs_before_kind_or_index_access() {
    let events = Rc::new(RefCell::new(Vec::new()));
    let calls = Rc::new(RefCell::new(Vec::new()));
    let equality = EqualityProvider {
        calls: Rc::clone(&calls),
    };
    let values = VisitProbe {
        visits: Rc::new(Cell::new(0)),
    };
    let result = moveaxis(
        array(&events),
        MoveAxisInput::tuple_with_equality(&values, &equality),
        MoveAxisInput::scalar_with_equality(&FailingIndex, &equality),
    )
    .unwrap();

    assert!(result.permutation.is_none());
    assert_eq!(&*calls.borrow(), &["mixed_equal"]);
    assert!(events.borrow().is_empty());
}

#[test]
fn tuple_and_list_axes_are_not_equal_even_with_equal_items() {
    let events = Rc::new(RefCell::new(Vec::new()));
    let values = [0_i32];
    let result = moveaxis(
        array(&events),
        MoveAxisInput::tuple(&values, &TEST_EQUALITY),
        MoveAxisInput::sequence(&values, &TEST_EQUALITY),
    )
    .unwrap();

    assert_eq!(result.permutation, Some(vec![0.into(), 1.into(), 2.into()]));
}

#[test]
fn tied_destinations_use_lexicographic_pair_order() {
    let events = Rc::new(RefCell::new(Vec::new()));
    let src = vec![2_i32, 0];
    let dst = vec![1_i32, 1];
    let result = moveaxis(
        array(&events),
        MoveAxisInput::sequence(&src, &TEST_EQUALITY),
        MoveAxisInput::sequence(&dst, &TEST_EQUALITY),
    )
    .unwrap();

    assert_eq!(result.permutation, Some(vec![1.into(), 2.into(), 0.into()]));
}

#[test]
fn negative_numpy_ndim_uses_empty_range_without_host_overflow() {
    let events = Rc::new(RefCell::new(Vec::new()));
    let mut value = array(&events);
    value.numpy_ndim = Ok(BigInt::from(-1));
    let result = moveaxis(
        value,
        MoveAxisInput::scalar(&0_i32, &TEST_EQUALITY),
        MoveAxisInput::scalar(&1_i32, &TEST_EQUALITY),
    )
    .unwrap();

    assert_eq!(result.permutation, Some(vec![0.into()]));
}

#[test]
fn huge_canonical_axis_reaches_transpose_without_narrowing() {
    let events = Rc::new(RefCell::new(Vec::new()));
    let huge: BigInt = (BigInt::from(1_u8) << 100) - 1_u8;
    let ndim: BigInt = huge.clone() + 1_u8;
    let mut value = array(&events);
    value.ndim = ndim;
    value.numpy_ndim = Ok(BigInt::from(-1));
    let result = moveaxis(
        value,
        MoveAxisInput::scalar(&huge, &TEST_EQUALITY),
        MoveAxisInput::scalar(&0_i32, &TEST_EQUALITY),
    )
    .unwrap();

    assert_eq!(result.permutation, Some(vec![huge]));
}
