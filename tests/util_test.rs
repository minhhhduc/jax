use num_bigint::BigInt;
use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::Arc;

use jax::_src::core::{SourceError, SourceErrorClass};
use jax::_src::util::{
    AxisError, AxisInput, AxisSequence, EqProtocol, HashProtocol, IndexProtocol, MergeValue,
    OrderedSet, OrderedSetProtocol, PyIndex, ShapeDimensionIndex, UtilErrorClass,
    canonicalize_axis, canonicalize_axis_tuple, canonicalize_axis_tuple_with_options,
    ceil_of_ratio, concatenate, flatten, merge_lists, partition_list, split_list,
    split_list_checked, stable_unique, stable_unique_fallible, stable_unique_protocol, subs_list,
    subs_list2, subvals, tuple_delete, tuple_insert, tuple_update, unflatten, unzip2, unzip3,
};

#[derive(Clone, Debug)]
struct ProtocolKey {
    id: u32,
    hash: u64,
    equality_error: bool,
}

impl HashProtocol for ProtocolKey {
    fn source_hash(&self) -> Result<u64, SourceError> {
        Ok(self.hash)
    }
}

impl EqProtocol for ProtocolKey {
    fn source_eq(&self, other: &Self) -> Result<bool, SourceError> {
        if self.equality_error || other.equality_error {
            return Err(SourceError::new(
                SourceErrorClass::ProviderError,
                "source equality failed",
            ));
        }
        Ok(self.id == other.id)
    }
}

struct HashErrorKey;

impl HashProtocol for HashErrorKey {
    fn source_hash(&self) -> Result<u64, SourceError> {
        Err(SourceError::new(
            SourceErrorClass::ProviderError,
            "source hash failed",
        ))
    }
}

impl EqProtocol for HashErrorKey {
    fn source_eq(&self, _other: &Self) -> Result<bool, SourceError> {
        Ok(true)
    }
}

struct HashThenFailKey {
    calls: std::rc::Rc<Cell<usize>>,
    id: u32,
    hash: u64,
    fail_after: usize,
}

impl HashProtocol for HashThenFailKey {
    fn source_hash(&self) -> Result<u64, SourceError> {
        let call = self.calls.get() + 1;
        self.calls.set(call);
        if call == self.fail_after {
            Err(SourceError::new(
                SourceErrorClass::ProviderError,
                "second source hash failed",
            ))
        } else {
            Ok(self.hash)
        }
    }
}

impl EqProtocol for HashThenFailKey {
    fn source_eq(&self, other: &Self) -> Result<bool, SourceError> {
        Ok(self.id == other.id)
    }
}

struct StatefulEqualityKey {
    calls: Rc<Cell<usize>>,
    events: Rc<RefCell<Vec<&'static str>>>,
    id: u32,
    hash: u64,
    second_result: Result<bool, &'static str>,
}

impl HashProtocol for StatefulEqualityKey {
    fn source_hash(&self) -> Result<u64, SourceError> {
        self.events.borrow_mut().push("hash");
        Ok(self.hash)
    }
}

impl EqProtocol for StatefulEqualityKey {
    fn source_eq(&self, other: &Self) -> Result<bool, SourceError> {
        other.events.borrow_mut().push("eq");
        let call = other.calls.get() + 1;
        other.calls.set(call);
        if call == 1 {
            Ok(false)
        } else if call == 2 {
            match other.second_result {
                Ok(result) => Ok(result),
                Err(message) => Err(SourceError::new(SourceErrorClass::ProviderError, message)),
            }
        } else {
            Ok(self.id == other.id)
        }
    }
}

struct RaisingIndexer;

impl IndexProtocol for RaisingIndexer {
    fn source_index(&self) -> Result<BigInt, SourceError> {
        Err(SourceError::new(
            SourceErrorClass::TracerIntegerConversionError,
            "traced axis cannot be converted",
        ))
    }
}

struct CountingRank {
    calls: Rc<Cell<usize>>,
}

impl PyIndex for CountingRank {
    fn to_bigint(&self) -> BigInt {
        self.calls.set(self.calls.get() + 1);
        BigInt::from(3_i32)
    }
}

struct FirstThenFailSequence {
    seen: Rc<RefCell<Vec<&'static str>>>,
}

impl AxisSequence for FirstThenFailSequence {
    fn visit_indices(
        &self,
        visit: &mut dyn FnMut(&dyn IndexProtocol) -> Result<(), AxisError>,
    ) -> Result<(), AxisError> {
        let first = 0_i32;
        self.seen.borrow_mut().push("first-getter");
        visit(&first)?;
        self.seen.borrow_mut().push("second-getter");
        visit(&RaisingIndexer)
    }
}

struct RecordingSequence<'a> {
    values: &'a [i32],
    seen: Rc<RefCell<Vec<i32>>>,
    fail_at: Option<usize>,
}

impl AxisSequence for RecordingSequence<'_> {
    fn visit_indices(
        &self,
        visit: &mut dyn FnMut(&dyn IndexProtocol) -> Result<(), AxisError>,
    ) -> Result<(), AxisError> {
        for (position, value) in self.values.iter().enumerate() {
            self.seen.borrow_mut().push(*value);
            if self.fail_at == Some(position) {
                return Err(AxisError::Source(SourceError::new(
                    SourceErrorClass::ProviderError,
                    "sequence getter failed",
                )));
            }
            visit(value)?;
        }
        Ok(())
    }
}

#[test]
fn unzips_one_shot_iterators_and_empty_inputs() {
    let pairs = (0..3).map(|x| (x, x.to_string()));
    assert_eq!(
        unzip2(pairs),
        (
            vec![0, 1, 2],
            vec!["0".to_owned(), "1".to_owned(), "2".to_owned()]
        )
    );
    assert_eq!(
        unzip3(std::iter::empty::<(u8, u16, u32)>()),
        (vec![], vec![], vec![])
    );
}

#[test]
fn subvals_preserves_negative_and_huge_index_behavior() {
    let values = vec![10, 20, 30];
    assert_eq!(
        subvals(&values, [(-1_i32, 99), (0_i32, 11)]).unwrap(),
        vec![11, 20, 99]
    );
    let huge = BigInt::from(1_u8) << 200;
    let error = subvals(&values, [(huge, 1)]).unwrap_err();
    assert_eq!(error.class(), UtilErrorClass::IndexError);
    assert_eq!(
        error.message(),
        "cannot fit 'int' into an index-sized integer"
    );
    let negative_huge: BigInt = -(BigInt::from(1_u8) << 200usize);
    let error = subvals(&values, [(negative_huge, 1)]).unwrap_err();
    assert_eq!(
        error.message(),
        "cannot fit 'int' into an index-sized integer"
    );
    let above_isize = BigInt::from(isize::MAX) + 1_u8;
    let below_isize = BigInt::from(isize::MIN) - 1_u8;
    assert_eq!(
        subvals(&values, [(above_isize, 1)]).unwrap_err().message(),
        "cannot fit 'int' into an index-sized integer"
    );
    assert_eq!(
        subs_list(&[Some(below_isize)], &values, [])
            .unwrap_err()
            .message(),
        "cannot fit 'int' into an index-sized integer"
    );
    assert_eq!(
        subvals(&values, [(99_i32, 1)]).unwrap_err().message(),
        "list assignment index out of range"
    );
    assert_eq!(
        subs_list(&[Some(99_i32)], &values, [])
            .unwrap_err()
            .message(),
        "list index out of range"
    );
}

#[test]
fn split_helpers_follow_python_slice_and_checked_assertion_rules() {
    assert_eq!(
        split_list(&[1, 2, 3, 4], &[2_i32, -1, 99]),
        vec![vec![1, 2], vec![3], vec![4], vec![]]
    );
    assert_eq!(
        split_list_checked(&[1, 2, 3], &[1_i32, 2]).unwrap(),
        vec![vec![1], vec![2, 3]]
    );
    let error = split_list_checked(&[1, 2, 3], &[-1_i32, 4]).unwrap_err();
    assert_eq!(error.class(), UtilErrorClass::AssertionError);
}

#[test]
fn partition_and_merge_validate_mask_counts() {
    assert_eq!(
        partition_list(&[false, true, false], &[1, 2, 3]).unwrap(),
        (vec![1, 3], vec![2])
    );
    assert_eq!(
        merge_lists(&[true, false, true], &[10], &[20, 30]).unwrap(),
        vec![
            MergeValue::True(20),
            MergeValue::False(10),
            MergeValue::True(30)
        ]
    );
    assert_eq!(
        partition_list(&[true], &[1, 2]).unwrap_err().class(),
        UtilErrorClass::AssertionError
    );
    assert_eq!(
        merge_lists(&[true], &[10], &[20]).unwrap_err().class(),
        UtilErrorClass::AssertionError
    );
}

#[test]
fn subs_list_consumes_base_sequentially_and_reports_exhaustion() {
    let source = vec![10, 20, 30];
    assert_eq!(
        subs_list(&[Some(-1_i32), None, None], &source, [40, 50]),
        Ok(vec![30, 40, 50])
    );
    assert_eq!(
        subs_list(&[None::<i32>, None], &source, [40])
            .unwrap_err()
            .class(),
        UtilErrorClass::StopIteration
    );
    assert_eq!(
        subs_list(&[Some(0_i32)], &source, [40, 50])
            .unwrap_err()
            .class(),
        UtilErrorClass::AssertionError
    );
    let huge = BigInt::from(1_u8) << 200;
    assert_eq!(
        subs_list(&[Some(huge)], &source, []).unwrap_err().class(),
        UtilErrorClass::IndexError
    );
}

#[test]
fn macros_share_function_implementations_and_evaluate_once() {
    let calls = RefCell::new(Vec::new());
    let pairs = {
        calls.borrow_mut().push(1);
        vec![(1, 2)]
    };
    assert_eq!(jax::macros::_src::util::unzip2!(pairs), (vec![1], vec![2]));
    assert_eq!(*calls.borrow(), vec![1]);

    let values = vec![1, 2];
    assert_eq!(
        jax::macros::_src::util::unzip3!(vec![(1, 2, 3)]),
        (vec![1], vec![2], vec![3])
    );
    assert_eq!(
        jax::macros::_src::util::subvals!(&values, [(0_i32, 9)]).unwrap(),
        vec![9, 2]
    );
    assert_eq!(
        jax::macros::_src::util::split_list!(&values, &[1_i32]),
        vec![vec![1], vec![2]]
    );
    assert_eq!(
        jax::macros::_src::util::split_list_checked!(&values, &[1_i32, 1]).unwrap(),
        vec![vec![1], vec![2]]
    );
    assert_eq!(
        jax::macros::_src::util::partition_list!(&[false, true], &values).unwrap(),
        (vec![1], vec![2])
    );
    assert_eq!(
        jax::macros::_src::util::merge_lists!(&[false, true], &[1], &[2]).unwrap(),
        vec![MergeValue::False(1), MergeValue::True(2)]
    );
    assert_eq!(
        jax::macros::_src::util::subs_list!(&[Some(0_i32), None], &values, [3]).unwrap(),
        vec![1, 3]
    );

    let order = RefCell::new(Vec::new());
    let result = jax::macros::_src::util::partition_list!(
        {
            order.borrow_mut().push("mask");
            &[true]
        },
        {
            order.borrow_mut().push("values");
            &[7]
        }
    )
    .unwrap();
    assert_eq!(result, (vec![], vec![7]));
    assert_eq!(*order.borrow(), vec!["mask", "values"]);
}

#[test]
fn cloned_elements_can_preserve_caller_supplied_identity() {
    let first = Arc::new(String::from("first"));
    let replacement = Arc::new(String::from("replacement"));
    let values = vec![Arc::clone(&first)];
    let result = subvals(&values, [(0_i32, Arc::clone(&replacement))]).unwrap();
    assert!(Arc::ptr_eq(&result[0], &replacement));
}

#[test]
fn subs_list2_preserves_branch_priority_and_base_cursor() {
    let source1 = vec![10, 20];
    let source2 = vec![30, 40];
    assert_eq!(
        subs_list2(
            &[Some(-1_i32), None, None],
            &[Some(0_i32), Some(1_i32), None],
            &source1,
            &source2,
            [50]
        ),
        Ok(vec![20, 40, 50])
    );
    assert_eq!(
        subs_list2(
            &[None::<i32>],
            &[] as &[Option<i32>],
            &source1,
            &source2,
            [],
        )
        .unwrap_err()
        .class(),
        UtilErrorClass::AssertionError
    );
    let huge: BigInt = BigInt::from(1_u8) << 200usize;
    assert_eq!(
        subs_list2(&[Some(huge)], &[None::<i32>], &source1, &source2, [])
            .unwrap_err()
            .message(),
        "cannot fit 'int' into an index-sized integer"
    );
}

#[test]
fn concatenate_and_unflatten_preserve_one_shot_order_and_exhaustion() {
    let nested = (0..3).map(|value| vec![value, value + 10]);
    assert_eq!(concatenate(nested), vec![0, 10, 1, 11, 2, 12]);
    assert_eq!(flatten([vec![1, 2], vec![3]]), vec![1, 2, 3]);
    assert_eq!(
        unflatten([1, 2, 3], &[0_i32, 2, 1]).unwrap(),
        vec![vec![], vec![1, 2], vec![3]]
    );
    assert_eq!(
        unflatten([1, 2], &[3_i32]).unwrap_err().class(),
        UtilErrorClass::StopIteration
    );
    assert_eq!(
        unflatten([1, 2], &[1_i32]).unwrap_err().class(),
        UtilErrorClass::AssertionError
    );
    let huge: BigInt = BigInt::from(1_u8) << 200usize;
    assert_eq!(
        unflatten([1, 2], &[huge]).unwrap_err().class(),
        UtilErrorClass::StopIteration
    );
    assert_eq!(
        unflatten([1, 2], &[-1_i32, 2]).unwrap(),
        vec![vec![], vec![1, 2]]
    );
}

#[test]
fn tuple_helpers_use_bare_assertion_tuple_diagnostics() {
    assert_eq!(tuple_insert(&[1, 3], 1_i32, 2).unwrap(), vec![1, 2, 3]);
    assert_eq!(tuple_insert(&[1, 3], 2_i32, 4).unwrap(), vec![1, 3, 4]);
    assert_eq!(tuple_delete(&[1, 2, 3], 1_i32).unwrap(), vec![1, 3]);
    assert_eq!(tuple_update(&[1, 2, 3], 1_i32, 8).unwrap(), vec![1, 8, 3]);
    let error = tuple_insert(&[1, 2], -1_i32, 3).unwrap_err();
    assert_eq!(error.class(), UtilErrorClass::AssertionError);
    assert_eq!(error.message(), "(-1, 2)");
    let huge: BigInt = BigInt::from(1_u8) << 200usize;
    assert_eq!(
        tuple_delete(&[1, 2], huge).unwrap_err().message(),
        "(1606938044258990275541962092341162602522202993782792835301376, 2)"
    );
}

#[test]
fn ceil_of_ratio_is_exact_for_all_signs_and_zero() {
    assert_eq!(ceil_of_ratio(5_i32, 2_i32).unwrap(), BigInt::from(3));
    assert_eq!(ceil_of_ratio(-5_i32, 2_i32).unwrap(), BigInt::from(-2));
    assert_eq!(ceil_of_ratio(5_i32, -2_i32).unwrap(), BigInt::from(-2));
    assert_eq!(ceil_of_ratio(-5_i32, -2_i32).unwrap(), BigInt::from(3));
    assert!(ceil_of_ratio(BigInt::from(1_u8) << 200usize, 3_i32).unwrap() > BigInt::from(0));
    let error = ceil_of_ratio(1_i32, 0_i32).unwrap_err();
    assert_eq!(error.class(), UtilErrorClass::ZeroDivisionError);
    assert_eq!(error.message(), "integer division or modulo by zero");
}

#[test]
fn round_two_macros_forward_all_new_helpers() {
    assert_eq!(
        jax::macros::_src::util::subs_list2!(&[Some(0_i32)], &[None::<i32>], &[1], &[], [])
            .unwrap(),
        vec![1]
    );
    assert_eq!(
        jax::macros::_src::util::concatenate!([vec![1], vec![2]]),
        vec![1, 2]
    );
    assert_eq!(
        jax::macros::_src::util::flatten!([vec![1], vec![2]]),
        vec![1, 2]
    );
    assert_eq!(
        jax::macros::_src::util::unflatten!([1, 2], &[1_i32, 1]).unwrap(),
        vec![vec![1], vec![2]]
    );
    assert_eq!(
        jax::macros::_src::util::tuple_insert!(&[1], 1_i32, 2).unwrap(),
        vec![1, 2]
    );
    assert_eq!(
        jax::macros::_src::util::tuple_delete!(&[1, 2], 0_i32).unwrap(),
        vec![2]
    );
    assert_eq!(
        jax::macros::_src::util::tuple_update!(&[1, 2], 0_i32, 3).unwrap(),
        vec![3, 2]
    );
    assert_eq!(
        jax::macros::_src::util::ceil_of_ratio!(5_i32, 2_i32).unwrap(),
        BigInt::from(3)
    );
}

#[test]
fn bool_indices_follow_python_integer_semantics_and_repr() {
    assert_eq!(subvals(&[10, 20], [(true, 99)]).unwrap(), vec![10, 99]);
    assert_eq!(
        split_list(&[10, 20], &[false, true]),
        vec![vec![], vec![10], vec![20]]
    );
    assert_eq!(split_list_checked(&[10], &[true]).unwrap(), vec![vec![10]]);
    assert_eq!(subs_list(&[Some(true)], &[10, 20], []).unwrap(), vec![20]);
    assert_eq!(
        subs_list2(&[Some(false)], &[None::<bool>], &[10], &[20], []).unwrap(),
        vec![10]
    );
    assert_eq!(unflatten([10], &[true]).unwrap(), vec![vec![10]]);
    assert_eq!(tuple_insert(&[10], false, 5).unwrap(), vec![5, 10]);
    assert_eq!(tuple_delete(&[10], false).unwrap(), Vec::<i32>::new());
    assert_eq!(tuple_update(&[10], false, 5).unwrap(), vec![5]);
    let error = tuple_delete::<bool, i32>(&[], true).unwrap_err();
    assert_eq!(error.message(), "(True, 0)");
    assert_eq!(ceil_of_ratio(true, true).unwrap(), BigInt::from(1));
    assert_eq!(
        ceil_of_ratio(true, false).unwrap_err().class(),
        UtilErrorClass::ZeroDivisionError
    );
    assert_eq!(
        jax::macros::_src::util::ceil_of_ratio!(true, true).unwrap(),
        BigInt::from(1)
    );
}

#[test]
fn axis_conversion_preserves_bool_bigint_and_dimension_repr() {
    assert_eq!(canonicalize_axis(&true, &3_i32).unwrap(), BigInt::from(1));
    assert_eq!(canonicalize_axis(&-1_i32, &3_i32).unwrap(), BigInt::from(2));

    let huge = BigInt::from(1_u8) << 200usize;
    let error = canonicalize_axis(&huge, &3_i32).unwrap_err();
    assert!(matches!(error, AxisError::ValueError { .. }));
    assert_eq!(
        error.message(),
        format!("axis {huge} is out of bounds for array of dimension 3")
    );

    let bool_rank_error = canonicalize_axis(&true, &true).unwrap_err();
    assert_eq!(
        bool_rank_error.message(),
        "axis 1 is out of bounds for array of dimension True"
    );
}

#[test]
fn axis_protocol_propagates_tracer_and_shape_adapter_errors() {
    let error = canonicalize_axis(&RaisingIndexer, &3_i32).unwrap_err();
    assert_eq!(
        error.source_class(),
        Some(SourceErrorClass::TracerIntegerConversionError)
    );
    assert_eq!(error.message(), "traced axis cannot be converted");

    let dimension = 2_i32;
    let adapted = ShapeDimensionIndex::new(&dimension);
    assert_eq!(
        canonicalize_axis(&adapted, &3_i32).unwrap(),
        BigInt::from(2)
    );
}

#[test]
fn shape_dimension_axis_adapter_preserves_primitive_index_diagnostics() {
    let float = 1.5_f64;
    let adapted = ShapeDimensionIndex::new(&float);
    let error = canonicalize_axis(&adapted, &3_i32).unwrap_err();
    assert_eq!(error.source_class(), Some(SourceErrorClass::TypeError));
    assert_eq!(
        error.message(),
        "'float' object cannot be interpreted as an integer"
    );

    let string = String::from("axis");
    let adapted = ShapeDimensionIndex::new(&string);
    let error = canonicalize_axis(&adapted, &3_i32).unwrap_err();
    assert_eq!(error.source_class(), Some(SourceErrorClass::TypeError));
    assert_eq!(
        error.message(),
        "'str' object cannot be interpreted as an integer"
    );
}

#[test]
fn axis_tuple_preserves_none_scalar_sequence_and_duplicate_order() {
    let negative_rank = BigInt::from(-5_i32);
    assert_eq!(
        canonicalize_axis_tuple(AxisInput::None, &negative_rank).unwrap(),
        Vec::<BigInt>::new()
    );
    assert_eq!(
        canonicalize_axis_tuple(AxisInput::None, &true).unwrap(),
        vec![BigInt::from(0)]
    );

    let scalar = -1_i32;
    assert_eq!(
        canonicalize_axis_tuple(AxisInput::scalar(&scalar), &3_i32).unwrap(),
        vec![BigInt::from(2)]
    );

    let seen = Rc::new(RefCell::new(Vec::new()));
    let values = [2_i32, -2, 0];
    let sequence = RecordingSequence {
        values: &values,
        seen: Rc::clone(&seen),
        fail_at: None,
    };
    assert_eq!(
        canonicalize_axis_tuple(AxisInput::sequence(&sequence), &3_i32).unwrap(),
        vec![BigInt::from(2), BigInt::from(1), BigInt::from(0)]
    );
    assert_eq!(*seen.borrow(), values);

    let duplicate = [0_i32, -3];
    let sequence = RecordingSequence {
        values: &duplicate,
        seen: Rc::new(RefCell::new(Vec::new())),
        fail_at: None,
    };
    let error = canonicalize_axis_tuple(AxisInput::sequence(&sequence), &3_i32).unwrap_err();
    assert_eq!(error.message(), "repeated axis: (0, 0)");
    assert_eq!(
        canonicalize_axis_tuple_with_options(AxisInput::sequence(&sequence), &3_i32, true).unwrap(),
        vec![BigInt::from(0), BigInt::from(0)]
    );
}

#[test]
fn axis_sequence_stops_on_first_getter_failure_before_duplicate_check() {
    let seen = Rc::new(RefCell::new(Vec::new()));
    let values = [0_i32, -3, 1];
    let sequence = RecordingSequence {
        values: &values,
        seen: Rc::clone(&seen),
        fail_at: Some(0),
    };
    let error = canonicalize_axis_tuple(AxisInput::sequence(&sequence), &3_i32).unwrap_err();
    assert_eq!(error.source_class(), Some(SourceErrorClass::ProviderError));
    assert_eq!(error.message(), "sequence getter failed");
    assert_eq!(*seen.borrow(), vec![0]);
}

#[test]
fn axis_protocol_and_rank_getters_keep_source_evaluation_order() {
    let calls = Rc::new(Cell::new(0));
    let rank = CountingRank {
        calls: Rc::clone(&calls),
    };
    let empty: [i32; 0] = [];
    assert_eq!(
        canonicalize_axis_tuple(AxisInput::sequence(&empty), &rank).unwrap(),
        Vec::<BigInt>::new()
    );
    assert_eq!(calls.get(), 0, "empty Sequence must not probe ndim");

    let calls = Rc::new(Cell::new(0));
    let rank = CountingRank {
        calls: Rc::clone(&calls),
    };
    let sequence = FirstThenFailSequence {
        seen: Rc::new(RefCell::new(Vec::new())),
    };
    let error = canonicalize_axis_tuple(AxisInput::sequence(&sequence), &rank).unwrap_err();
    assert_eq!(
        error.source_class(),
        Some(SourceErrorClass::TracerIntegerConversionError)
    );
    assert_eq!(error.message(), "traced axis cannot be converted");
    assert_eq!(
        calls.get(),
        1,
        "rank is probed only for the successful first item"
    );
    assert_eq!(
        *sequence.seen.borrow(),
        vec!["first-getter", "second-getter"]
    );

    let calls = Rc::new(Cell::new(0));
    let rank = CountingRank {
        calls: Rc::clone(&calls),
    };
    let error = canonicalize_axis_tuple(AxisInput::scalar(&RaisingIndexer), &rank).unwrap_err();
    assert_eq!(error.message(), "traced axis cannot be converted");
    assert_eq!(calls.get(), 0, "axis conversion precedes rank conversion");
}

#[test]
fn huge_none_rank_reports_overflow_without_narrowing_or_allocation() {
    let huge = BigInt::from(isize::MAX) + 1_u8;
    let error = canonicalize_axis_tuple(AxisInput::None, &huge).unwrap_err();
    assert!(matches!(error, AxisError::OverflowError { .. }));
    assert_eq!(
        error.message(),
        "Python int too large to convert to C ssize_t"
    );
}

#[test]
fn axis_and_name_macros_share_core_and_evaluate_arguments_once() {
    let events = RefCell::new(Vec::new());
    let axis_value = {
        events.borrow_mut().push("axis");
        -1_i32
    };
    let ndim = {
        events.borrow_mut().push("ndim");
        3_i32
    };
    assert_eq!(
        jax::macros::_src::util::canonicalize_axis!(&axis_value, &ndim).unwrap(),
        BigInt::from(2)
    );
    assert_eq!(*events.borrow(), vec!["axis", "ndim"]);

    let values = [0_i32, -3];
    assert_eq!(
        jax::macros::_src::util::canonicalize_axis_tuple!(
            AxisInput::sequence(&values),
            &3_i32,
            true,
        )
        .unwrap(),
        vec![BigInt::from(0), BigInt::from(0)]
    );
    assert_eq!(
        jax::macros::_src::util::canonicalize_axis_tuple!(AxisInput::sequence(&values), &3_i32,)
            .unwrap_err()
            .message(),
        "repeated axis: (0, 0)"
    );
    assert_eq!(jax::macros::_src::util::wrap_name!("jit", "f"), "jit(f)");
}

struct RecordingItems {
    values: std::vec::IntoIter<i32>,
    calls: Rc<Cell<usize>>,
}

impl Iterator for RecordingItems {
    type Item = i32;

    fn next(&mut self) -> Option<Self::Item> {
        let item = self.values.next();
        if item.is_some() {
            self.calls.set(self.calls.get() + 1);
        }
        item
    }
}

#[test]
fn stable_unique_eagerly_consumes_and_preserves_first_order() {
    let calls = Rc::new(Cell::new(0));
    let items = RecordingItems {
        values: vec![3, 1, 3, 2, 1].into_iter(),
        calls: Rc::clone(&calls),
    };
    let unique = stable_unique(items);
    assert_eq!(calls.get(), 5);
    assert_eq!(unique, vec![3, 1, 2]);
}

#[test]
fn stable_unique_macro_evaluates_input_once() {
    let calls = Cell::new(0);
    let unique = jax::macros::_src::util::stable_unique!({
        calls.set(calls.get() + 1);
        vec![2, 2, 1]
    });
    assert_eq!(calls.get(), 1);
    assert_eq!(unique, vec![2, 1]);
}

#[test]
fn ordered_set_preserves_insertion_order_and_membership() {
    let mut set = OrderedSet::new();
    set.add("first");
    set.add("first");
    set.update(["second", "first", "third"]);
    assert_eq!(set.len(), 3);
    assert!(set.contains(&"second"));
    assert!(!set.contains(&"missing"));
    assert_eq!(
        set.iter().copied().collect::<Vec<_>>(),
        vec!["first", "second", "third"]
    );
}

#[test]
fn ordered_set_macro_shares_constructor() {
    let mut set: OrderedSet<i32> = jax::macros::_src::util::ordered_set!();
    set.update([4, 4, 5]);
    assert_eq!(set.iter().copied().collect::<Vec<_>>(), vec![4, 5]);
}

#[test]
fn fallible_protocol_unique_preserves_first_value_and_propagates_iterator_errors() {
    let values = vec![
        Ok(ProtocolKey {
            id: 1,
            hash: 7,
            equality_error: false,
        }),
        Ok(ProtocolKey {
            id: 1,
            hash: 7,
            equality_error: false,
        }),
        Err(SourceError::new(
            SourceErrorClass::ProviderError,
            "iterator failed",
        )),
    ];
    let error = stable_unique_fallible(values).unwrap_err();
    assert_eq!(error.class, SourceErrorClass::ProviderError);
    assert_eq!(error.message, "iterator failed");

    let unique = stable_unique_protocol([
        ProtocolKey {
            id: 1,
            hash: 7,
            equality_error: false,
        },
        ProtocolKey {
            id: 1,
            hash: 7,
            equality_error: false,
        },
        ProtocolKey {
            id: 2,
            hash: 9,
            equality_error: false,
        },
    ])
    .unwrap();
    assert_eq!(
        unique.iter().map(|value| value.id).collect::<Vec<_>>(),
        [1, 2]
    );
}

#[test]
fn fallible_ordered_set_uses_identity_before_equality_and_aliases_values() {
    let shared = std::sync::Arc::new(ProtocolKey {
        id: 1,
        hash: 3,
        equality_error: true,
    });
    let mut set = OrderedSetProtocol::new();
    set.add(std::sync::Arc::clone(&shared)).unwrap();
    // The same source object is a duplicate through identity and must not
    // invoke its failing equality callback.
    set.add(std::sync::Arc::clone(&shared)).unwrap();
    assert_eq!(set.len(), 1);
    assert!(std::sync::Arc::ptr_eq(set.iter().next().unwrap(), &shared));
}

#[test]
fn fallible_ordered_set_collision_failure_does_not_append_or_continue_update() {
    let mut set = OrderedSetProtocol::new();
    set.add(ProtocolKey {
        id: 1,
        hash: 11,
        equality_error: false,
    })
    .unwrap();

    let error = set
        .add(ProtocolKey {
            id: 2,
            hash: 11,
            equality_error: true,
        })
        .unwrap_err();
    assert_eq!(error.class, SourceErrorClass::ProviderError);
    assert_eq!(set.len(), 1);

    let error = set
        .update([
            Ok(ProtocolKey {
                id: 3,
                hash: 12,
                equality_error: false,
            }),
            Err(SourceError::new(
                SourceErrorClass::AttributeError,
                "update failed",
            )),
            Ok(ProtocolKey {
                id: 4,
                hash: 13,
                equality_error: false,
            }),
        ])
        .unwrap_err();
    assert_eq!(error.class, SourceErrorClass::AttributeError);
    assert_eq!(set.len(), 2);
    assert_eq!(set.iter().map(|value| value.id).collect::<Vec<_>>(), [1, 3]);
}

#[test]
fn fallible_ordered_set_hash_failure_leaves_existing_entries() {
    let mut set = OrderedSetProtocol::new();
    set.add(HashErrorKey).unwrap_err();
    assert!(set.is_empty());
}

#[test]
fn fallible_ordered_set_second_hash_failure_does_not_append() {
    let existing_calls = std::rc::Rc::new(Cell::new(0));
    let calls = std::rc::Rc::new(Cell::new(0));
    let mut set = OrderedSetProtocol::new();
    set.add(HashThenFailKey {
        calls: std::rc::Rc::clone(&existing_calls),
        id: 1,
        hash: 16,
        fail_after: usize::MAX,
    })
    .unwrap();
    let error = set
        .add(HashThenFailKey {
            calls: std::rc::Rc::clone(&calls),
            id: 2,
            hash: 17,
            fail_after: 2,
        })
        .unwrap_err();
    assert_eq!(error.message, "second source hash failed");
    assert_eq!(calls.get(), 2);
    assert_eq!(set.len(), 1);
}

#[test]
fn fallible_ordered_set_second_equality_failure_preserves_probe_order_and_state() {
    let existing_events = Rc::new(RefCell::new(Vec::new()));
    let candidate_events = Rc::new(RefCell::new(Vec::new()));
    let candidate_calls = Rc::new(Cell::new(0));
    let mut set = OrderedSetProtocol::new();
    set.add(StatefulEqualityKey {
        calls: Rc::new(Cell::new(0)),
        events: Rc::clone(&existing_events),
        id: 1,
        hash: 22,
        second_result: Ok(false),
    })
    .unwrap();

    let error = set
        .add(StatefulEqualityKey {
            calls: Rc::clone(&candidate_calls),
            events: Rc::clone(&candidate_events),
            id: 2,
            hash: 22,
            second_result: Err("second equality failed"),
        })
        .unwrap_err();
    assert_eq!(error.class, SourceErrorClass::ProviderError);
    assert_eq!(error.message, "second equality failed");
    assert_eq!(candidate_calls.get(), 2);
    assert_eq!(&*candidate_events.borrow(), &["hash", "eq", "hash", "eq"]);
    assert_eq!(set.len(), 1);
    assert_eq!(set.iter().map(|value| value.id).collect::<Vec<_>>(), [1]);
}

#[test]
fn fallible_ordered_set_keeps_ordered_append_when_second_probe_finds_duplicate() {
    let candidate_calls = Rc::new(Cell::new(0));
    let candidate_events = Rc::new(RefCell::new(Vec::new()));
    let mut set = OrderedSetProtocol::new();
    set.add(StatefulEqualityKey {
        calls: Rc::new(Cell::new(0)),
        events: Rc::new(RefCell::new(Vec::new())),
        id: 1,
        hash: 23,
        second_result: Ok(false),
    })
    .unwrap();
    set.add(StatefulEqualityKey {
        calls: Rc::clone(&candidate_calls),
        events: Rc::clone(&candidate_events),
        id: 2,
        hash: 23,
        second_result: Ok(true),
    })
    .unwrap();

    assert_eq!(candidate_calls.get(), 2);
    assert_eq!(set.len(), 2);
    assert_eq!(set.iter().map(|value| value.id).collect::<Vec<_>>(), [1, 2]);
    assert!(set.contains(set.iter().next().unwrap()).unwrap());
    // The second probe found an equal value, so the source set did not add
    // this candidate even though the already-taken branch appended it to the
    // ordered list.  A representation that inserts into membership here
    // would incorrectly return true through the candidate's identity path.
    let appended = set.iter().nth(1).unwrap();
    assert!(!set.contains(appended).unwrap());
}

#[test]
fn fallible_collection_macros_forward_once_to_shared_protocol_core() {
    let calls = Cell::new(0);
    let unique = jax::macros::_src::util::stable_unique_protocol!({
        calls.set(calls.get() + 1);
        [
            ProtocolKey {
                id: 1,
                hash: 3,
                equality_error: false,
            },
            ProtocolKey {
                id: 1,
                hash: 3,
                equality_error: false,
            },
        ]
    })
    .unwrap();
    assert_eq!(calls.get(), 1);
    assert_eq!(unique.len(), 1);

    let mut set: OrderedSetProtocol<ProtocolKey> = jax::macros::_src::util::ordered_set_protocol!();
    set.add(ProtocolKey {
        id: 2,
        hash: 4,
        equality_error: false,
    })
    .unwrap();
    assert_eq!(set.len(), 1);
}
