use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::Arc;

use jax::_src::core::{SourceError, SourceErrorClass};
use jax::_src::mesh_utils::{DeviceGrid, DeviceInput};
use num_bigint::BigInt;

#[derive(Debug)]
struct Handle {
    id: usize,
}

fn handles(count: usize) -> Vec<Arc<Handle>> {
    (0..count).map(|id| Arc::new(Handle { id })).collect()
}

#[test]
fn reshape_and_transpose_share_storage_but_gather_copies() {
    let root = DeviceGrid::from_vec((0..6).collect::<Vec<_>>(), &[2, 3]).unwrap();
    let reshaped = root.reshape(&[3, 2]).unwrap();
    assert_eq!(reshaped.strides(), &[2, 1]);
    reshaped.set(&[2, 1], 77).unwrap();
    assert_eq!(root.get(&[1, 2]).unwrap(), 77);

    let transposed = root.transpose(&[1, 0]).unwrap();
    assert_eq!(transposed.shape(), &[3, 2]);
    transposed.set(&[0, 1], 88).unwrap();
    assert_eq!(root.get(&[1, 0]).unwrap(), 88);

    let gathered = root.gather_axis(1, &[2, 0]).unwrap();
    assert_ne!(root.storage_id(), gathered.storage_id());
    gathered.set(&[0, 0], 99).unwrap();
    assert_eq!(root.get(&[0, 2]).unwrap(), 2);
    assert_eq!(gathered.to_vec().unwrap(), vec![99, 0, 77, 88]);
}

#[test]
fn device_len_uses_axis_zero_and_rank_zero_matches_numpy() {
    let grid = DeviceGrid::from_vec((0..8).collect::<Vec<_>>(), &[4, 2]).unwrap();
    assert_eq!(grid.device_len().unwrap(), 4);

    let scalar = DeviceGrid::from_vec(vec![0], &[]).unwrap();
    let error = scalar.device_len().unwrap_err();
    assert_eq!(error.class, SourceErrorClass::TypeError);
    assert_eq!(error.message, "len() of unsized object");
}

#[test]
fn reshape_accepts_one_unknown_dimension_and_preserves_source_errors() {
    let grid = DeviceGrid::from_vec((0..8).collect::<Vec<_>>(), &[4, 2]).unwrap();
    let inferred = grid.reshape(&[BigInt::from(-1_i8)]).unwrap();
    assert_eq!(inferred.shape(), &[8]);
    assert_eq!(inferred.to_vec().unwrap(), (0..8).collect::<Vec<_>>());

    let multiple = grid
        .reshape(&vec![BigInt::from(-1_i8), BigInt::from(-2_i8)])
        .unwrap_err();
    assert_eq!(multiple.class, SourceErrorClass::ValueError);
    assert_eq!(multiple.message, "can only specify one unknown dimension");

    let zero_unknown = DeviceGrid::from_vec(Vec::<i32>::new(), &[0]).unwrap();
    let error = zero_unknown
        .reshape(&vec![BigInt::from(0_i8), BigInt::from(-1_i8)])
        .unwrap_err();
    assert_eq!(error.class, SourceErrorClass::ValueError);
    assert_eq!(
        error.message,
        "cannot reshape array of size 0 into shape (0,newaxis)"
    );
}

#[test]
fn reshape_uses_numpy_dimension_conversion_and_compact_diagnostics() {
    let grid = DeviceGrid::from_vec((0..8).collect::<Vec<_>>(), &[8]).unwrap();

    let leading_unknown = grid
        .reshape(&vec![BigInt::from(-1_i8), BigInt::from(0_i8)])
        .unwrap_err();
    assert_eq!(
        leading_unknown.message,
        "cannot reshape array of size 8 into shape (0)"
    );

    let later_unknown = grid
        .reshape(&vec![BigInt::from(0_i8), BigInt::from(-1_i8)])
        .unwrap_err();
    assert_eq!(
        later_unknown.message,
        "cannot reshape array of size 8 into shape (0,newaxis)"
    );

    let positive = grid
        .reshape(&[BigInt::from(3_i8), BigInt::from(3_i8)])
        .unwrap_err();
    assert_eq!(
        positive.message,
        "cannot reshape array of size 8 into shape (3,3)"
    );

    let huge_positive = grid
        .reshape(&[BigInt::from(isize::MAX) + BigInt::from(1_u8)])
        .unwrap_err();
    assert_eq!(huge_positive.message, "Maximum allowed dimension exceeded");

    let huge_negative = grid
        .reshape(&[BigInt::from(isize::MIN) - BigInt::from(1_u8)])
        .unwrap_err();
    assert_eq!(huge_negative.message, "Maximum allowed dimension exceeded");

    let overflow_before_zero = DeviceGrid::<usize>::from_vec(Vec::new(), &[0])
        .unwrap()
        .reshape(&[
            BigInt::from(isize::MAX),
            BigInt::from(2_u8),
            BigInt::from(0_u8),
        ])
        .unwrap_err();
    assert_eq!(
        overflow_before_zero.message,
        "cannot reshape array of size 0 into shape (9223372036854775807,2,0)"
    );

    let too_many_axes = grid.reshape(&vec![BigInt::from(1_u8); 65]).unwrap_err();
    assert_eq!(
        too_many_axes.message,
        "maximum supported dimension for an ndarray is currently 64, found 65"
    );
}

#[test]
fn gather_reports_numpy_axis_size_and_index_order() {
    let grid = DeviceGrid::from_vec((0..4).collect::<Vec<_>>(), &[2, 2]).unwrap();
    let error = grid.gather_axis(1, &[2]).unwrap_err();
    assert_eq!(error.class, SourceErrorClass::IndexError);
    assert_eq!(
        error.message,
        "index 2 is out of bounds for axis 1 with size 2"
    );
}

#[test]
fn gather_on_scalar_reports_numpy_rank_index_error() {
    let grid = DeviceGrid::from_vec(vec![7_usize], &[]).unwrap();
    let error = grid.gather(&[0]).unwrap_err();
    assert_eq!(error.class, SourceErrorClass::IndexError);
    assert_eq!(
        error.message,
        "too many indices for array: array is 0-dimensional, but 1 were indexed"
    );
}

#[test]
fn gather_preserves_identity_bearing_device_handles() {
    let source = handles(4);
    let grid = DeviceGrid::from_vec(source.clone(), &[4]).unwrap();
    let gathered = grid.gather(&[0, 3, 1]).unwrap();
    for (index, expected) in [0, 3, 1].into_iter().enumerate() {
        assert!(Arc::ptr_eq(
            &gathered.get(&[index]).unwrap(),
            &source[expected]
        ));
        assert_eq!(gathered.get(&[index]).unwrap().id, expected);
    }
}

#[test]
fn arbitrary_precision_shape_is_checked_before_host_narrowing() {
    let grid = DeviceGrid::<usize>::from_vec(Vec::new(), &[0]).unwrap();
    let shape = vec![BigInt::from(1_u8) << 300_usize, BigInt::from(0_u8)];
    let error = grid.reshape(&shape).unwrap_err();
    assert_eq!(error.class, SourceErrorClass::ValueError);
    assert_eq!(error.message, "Maximum allowed dimension exceeded");
}

#[derive(Debug)]
struct CloneProbe {
    clones: Rc<Cell<usize>>,
}

impl Clone for CloneProbe {
    fn clone(&self) -> Self {
        self.clones.set(self.clones.get() + 1);
        Self {
            clones: Rc::clone(&self.clones),
        }
    }
}

#[test]
fn successful_view_reshape_does_not_clone_device_objects() {
    let clones = Rc::new(Cell::new(0));
    let grid = DeviceGrid::from_vec(
        (0..6)
            .map(|_| CloneProbe {
                clones: Rc::clone(&clones),
            })
            .collect(),
        &[2, 3],
    )
    .unwrap();
    let view = grid.reshape(&[3, 2]).unwrap();
    assert_eq!(view.shape(), &[3, 2]);
    assert_eq!(clones.get(), 0);
}

type ReentryCallback = Rc<RefCell<Option<Rc<dyn Fn()>>>>;

struct ReentrantClone {
    callback: ReentryCallback,
}

impl Clone for ReentrantClone {
    fn clone(&self) -> Self {
        let callback = self.callback.borrow().clone();
        if let Some(callback) = callback {
            callback();
        }
        Self {
            callback: Rc::clone(&self.callback),
        }
    }
}

struct ReentrantDrop {
    callback: ReentryCallback,
}

impl Drop for ReentrantDrop {
    fn drop(&mut self) {
        let callback = self.callback.borrow_mut().take();
        if let Some(callback) = callback {
            callback();
        }
    }
}

#[test]
fn cloning_a_device_can_reenter_grid_after_storage_borrow_is_released() {
    let callback = Rc::new(RefCell::new(None));
    let grid = DeviceGrid::from_vec(
        vec![ReentrantClone {
            callback: Rc::clone(&callback),
        }],
        &[1],
    )
    .unwrap();
    let reentrant_grid = grid.clone();
    let callback_for_reentry = Rc::clone(&callback);
    *callback.borrow_mut() = Some(Rc::new(move || {
        assert_eq!(reentrant_grid.shape(), &[1]);
        let _ = reentrant_grid.set(
            &[0],
            ReentrantClone {
                callback: Rc::clone(&callback_for_reentry),
            },
        );
    }));
    let values = grid.to_vec().unwrap();
    assert_eq!(values.len(), 1);
}

#[test]
fn dropping_a_device_can_reenter_grid_after_storage_borrow_is_released() {
    let callback = Rc::new(RefCell::new(None));
    let grid = DeviceGrid::from_vec(
        vec![ReentrantDrop {
            callback: Rc::clone(&callback),
        }],
        &[1],
    )
    .unwrap();
    let reentrant_grid = grid.clone();
    let callback_for_reentry = Rc::clone(&callback);
    *callback.borrow_mut() = Some(Rc::new(move || {
        assert_eq!(reentrant_grid.shape(), &[1]);
        reentrant_grid
            .set(
                &[0],
                ReentrantDrop {
                    callback: Rc::clone(&callback_for_reentry),
                },
            )
            .unwrap();
    }));
    grid.set(
        &[0],
        ReentrantDrop {
            callback: Rc::clone(&callback),
        },
    )
    .unwrap();
}

#[test]
fn signed_strided_views_delegate_indexing_and_preserve_aliases() {
    let grid = DeviceGrid::from_strided((0..6).collect::<Vec<_>>(), &[2, 3], 5, &[-3, -1]).unwrap();
    assert_eq!(grid.to_vec().unwrap().len(), 6);
    assert_eq!(grid.get(&[0, 0]).unwrap(), 5);
    assert_eq!(grid.get(&[1, 2]).unwrap(), 0);
    let transposed = grid.transpose(&[1, 0]).unwrap();
    transposed.set(&[2, 1], 42).unwrap();
    assert_eq!(grid.get(&[1, 2]).unwrap(), 42);
    let copied = grid.reshape(&[3, 2]).unwrap();
    copied.set(&[0, 0], 99).unwrap();
    assert_eq!(grid.get(&[0, 0]).unwrap(), 5);
}

#[test]
fn overlapping_and_zero_stride_views_share_writable_slots() {
    let overlapping = DeviceGrid::from_strided(vec![0, 1, 2, 3], &[2, 2], 0, &[1, 1]).unwrap();
    assert_eq!(overlapping.get(&[0, 1]).unwrap(), 1);
    assert_eq!(overlapping.get(&[1, 0]).unwrap(), 1);
    overlapping.set(&[0, 1], 9).unwrap();
    assert_eq!(overlapping.get(&[1, 0]).unwrap(), 9);

    let zero_stride = DeviceGrid::from_strided(vec![0, 1], &[2, 2], 0, &[0, 1]).unwrap();
    zero_stride.set(&[0, 1], 8).unwrap();
    assert_eq!(zero_stride.get(&[1, 1]).unwrap(), 8);
    zero_stride.set(&[1, 0], 7).unwrap();
    assert_eq!(zero_stride.get(&[0, 0]).unwrap(), 7);
}

#[test]
fn raw_layout_limits_are_rejected_before_writes() {
    let extreme_stride = DeviceGrid::from_strided(vec![0, 1], &[2], 0, &[isize::MAX]);
    assert_eq!(
        extreme_stride.unwrap_err().class,
        SourceErrorClass::ValueError
    );

    let extreme_dimension =
        DeviceGrid::from_strided(Vec::<usize>::new(), &[usize::MAX, 0], 0, &[1, 1]);
    assert_eq!(
        extreme_dimension.unwrap_err().class,
        SourceErrorClass::ValueError
    );
}

#[test]
fn function_and_macro_forms_evaluate_each_input_once() {
    let shape_calls = Rc::new(RefCell::new(0_u8));
    let device_calls = Rc::new(RefCell::new(0_u8));
    let shape_counter = Rc::clone(&shape_calls);
    let device_counter = Rc::clone(&device_calls);
    let result = jax::macros::_src::mesh_utils::_tpu_v2_v3_create_device_mesh!(
        {
            *shape_counter.borrow_mut() += 1;
            [2_usize, 4]
        },
        {
            *device_counter.borrow_mut() += 1;
            handles(8)
        },
    )
    .unwrap();
    assert_eq!(*shape_calls.borrow(), 1);
    assert_eq!(*device_calls.borrow(), 1);
    assert_eq!(result.shape(), &[2, 4]);
}

struct FailingInput {
    events: Rc<RefCell<Vec<&'static str>>>,
    length: Result<usize, SourceErrorClass>,
    conversion: Result<Vec<usize>, SourceErrorClass>,
}

impl DeviceInput<usize> for FailingInput {
    fn device_len(&self) -> Result<usize, SourceError> {
        self.events.borrow_mut().push("len");
        self.length
            .map_err(|class| SourceError::new(class, "device length failed"))
    }

    fn as_device_grid(&self) -> Result<DeviceGrid<usize>, SourceError> {
        self.events.borrow_mut().push("asarray");
        self.conversion
            .clone()
            .map_err(|class| SourceError::new(class, "device conversion failed"))
            .and_then(|values| DeviceGrid::from_vec(values.clone(), &[values.len()]))
    }
}

#[test]
fn provider_failure_and_branch_order_are_preserved() {
    let events = Rc::new(RefCell::new(Vec::new()));
    let input = FailingInput {
        events: Rc::clone(&events),
        length: Ok(4),
        conversion: Err(SourceErrorClass::ProviderError),
    };
    let error = jax::_src::mesh_utils::_v4i_v8i_create_device_mesh(&[2, 2], &input).unwrap_err();
    assert_eq!(error.class, SourceErrorClass::ProviderError);
    assert_eq!(&*events.borrow(), &["len", "asarray"]);

    events.borrow_mut().clear();
    let input = FailingInput {
        events: Rc::clone(&events),
        length: Ok(7),
        conversion: Err(SourceErrorClass::ProviderError),
    };
    let error = jax::_src::mesh_utils::_tpu_v2_v3_create_device_mesh(&[1, 7], &input).unwrap_err();
    assert_eq!(error.class, SourceErrorClass::ProviderError);
    assert_eq!(&*events.borrow(), &["len", "asarray"]);
}
