use std::cell::RefCell;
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
    assert!(error.message.contains("too large"));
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
