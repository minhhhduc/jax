use std::cell::RefCell;
use std::rc::Rc;

use jax::_src::core::{SourceError, SourceErrorClass};
use jax::_src::util::{MoveAxisArray, MoveAxisInput, moveaxis};
use num_bigint::BigInt;

#[derive(Debug)]
struct Array {
    ndim: BigInt,
    numpy_ndim: Result<BigInt, (SourceErrorClass, String)>,
    events: Rc<RefCell<Vec<String>>>,
    permutation: Option<Vec<usize>>,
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

    fn source_transpose(mut self, permutation: &[usize]) -> Result<Self, SourceError> {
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

#[test]
fn scalar_moveaxis_preserves_source_order_and_transpose_permutation() {
    let events = Rc::new(RefCell::new(Vec::new()));
    let result = moveaxis(
        array(&events),
        MoveAxisInput::scalar(&0_i32),
        MoveAxisInput::scalar(&2_i32),
    )
    .unwrap();

    assert_eq!(result.permutation, Some(vec![1, 2, 0]));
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
        MoveAxisInput::sequence(&src),
        MoveAxisInput::sequence(&dst),
    )
    .unwrap();

    assert_eq!(result.permutation, Some(vec![2, 1, 0]));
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
        MoveAxisInput::sequence(&src),
        MoveAxisInput::sequence(&dst),
    )
    .unwrap();

    assert_eq!(result.permutation, Some(vec![1, 0, 2]));
}

#[test]
fn equal_axes_return_before_any_array_provider_access() {
    let events = Rc::new(RefCell::new(Vec::new()));
    let result = moveaxis(
        array(&events),
        MoveAxisInput::scalar(&1_i32),
        MoveAxisInput::scalar(&1_i32),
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
        MoveAxisInput::scalar(&0_i32),
        MoveAxisInput::scalar(&1_i32),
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
        MoveAxisInput::scalar(&0_i32),
        MoveAxisInput::scalar(&1_i32),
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
            MoveAxisInput::scalar(&0_i32)
        },
        {
            dst_calls += 1;
            MoveAxisInput::scalar(&1_i32)
        },
    )
    .unwrap();

    assert_eq!(result.permutation, Some(vec![1, 0, 2]));
    assert_eq!((x_calls, src_calls, dst_calls), (1, 1, 1));
}
