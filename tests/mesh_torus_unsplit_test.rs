use std::cell::RefCell;
use std::rc::Rc;

use jax::_src::core::{SourceError, SourceErrorClass};
use jax::_src::mesh_utils::{
    _create_device_mesh_for_nd_torus, _create_device_mesh_for_nd_torus_with_options, DeviceGrid,
    DeviceKindInput, MeshShapeInput,
};
use num_bigint::BigInt;

enum KindState {
    Missing,
    Kind(String),
    Error(SourceErrorClass, String),
}

struct Handle {
    id: usize,
    kind: Rc<RefCell<KindState>>,
}

impl Handle {
    fn plain(id: usize) -> Self {
        Self {
            id,
            kind: Rc::new(RefCell::new(KindState::Missing)),
        }
    }

    fn with_kind(id: usize, kind: &str) -> Self {
        Self {
            id,
            kind: Rc::new(RefCell::new(KindState::Kind(kind.to_owned()))),
        }
    }
}

impl DeviceKindInput for Handle {
    fn device_kind(&self) -> Result<Option<String>, SourceError> {
        match &*self.kind.borrow() {
            KindState::Missing => Ok(None),
            KindState::Kind(kind) => Ok(Some(kind.clone())),
            KindState::Error(class, message) => Err(SourceError::new(*class, message.clone())),
        }
    }
}

fn grid(shape: &[usize]) -> DeviceGrid<Rc<Handle>> {
    let len = shape.iter().product();
    DeviceGrid::from_vec(
        (0..len).map(|id| Rc::new(Handle::plain(id))).collect(),
        shape,
    )
    .unwrap()
}

fn expected_assignment(shape: &[usize], axes: &[&[usize]]) -> ndarray::Array2<i64> {
    let mut result = ndarray::Array2::from_elem((shape.len(), axes.len()), 1_i64);
    for (logical_axis, physical_axes) in axes.iter().enumerate() {
        for &physical_axis in *physical_axes {
            result[(physical_axis, logical_axis)] = shape[physical_axis] as i64;
        }
    }
    result
}

#[test]
fn unsplit_assignment_matches_direct_upstream_cases() {
    let cases = [
        (
            &[2, 2, 1][..],
            &[1, 1, 4][..],
            &[&[][..], &[][..], &[0, 1, 2][..]][..],
        ),
        (
            &[2, 2, 4][..],
            &[1, 4, 4][..],
            &[&[][..], &[2][..], &[0, 1][..]][..],
        ),
        (
            &[4, 4, 4][..],
            &[1, 16, 4][..],
            &[&[][..], &[1, 2][..], &[0][..]][..],
        ),
        (
            &[4, 4, 8][..],
            &[1, 16, 8][..],
            &[&[][..], &[0, 1][..], &[2][..]][..],
        ),
        (
            &[4, 4, 8][..],
            &[1, 8, 16][..],
            &[&[][..], &[2][..], &[0, 1][..]][..],
        ),
        (
            &[4, 4, 8][..],
            &[16, 8, 1][..],
            &[&[0, 1][..], &[2][..], &[][..]][..],
        ),
        (
            &[4, 8, 8][..],
            &[1, 32, 8][..],
            &[&[][..], &[0, 2][..], &[1][..]][..],
        ),
        (
            &[8, 8, 8][..],
            &[1, 64, 8][..],
            &[&[][..], &[1, 2][..], &[0][..]][..],
        ),
        (
            &[8, 8, 16][..],
            &[1, 64, 16][..],
            &[&[][..], &[0, 1][..], &[2][..]][..],
        ),
        (&[8, 8, 1][..], &[8, 8][..], &[&[1][..], &[0, 2][..]][..]),
    ];
    for (physical_shape, logical_shape, axes) in cases {
        let physical = grid(physical_shape);
        let (logical, assignment) =
            _create_device_mesh_for_nd_torus(&physical, logical_shape).unwrap();
        assert_eq!(logical.shape(), logical_shape);
        assert_eq!(assignment, expected_assignment(physical_shape, axes));
    }
}

#[test]
fn unsplit_preserves_device_identity_through_view_reshape() {
    let physical = grid(&[2, 2]);
    let source = physical.to_vec().unwrap();
    let (logical, _) = _create_device_mesh_for_nd_torus(&physical, &[4]).unwrap();
    let output = logical.to_vec().unwrap();
    assert!(
        output
            .iter()
            .zip(source.iter())
            .all(|(actual, expected)| Rc::ptr_eq(actual, expected) && actual.id == expected.id)
    );
}

#[test]
fn unsplit_rejects_infeasible_axis_with_exact_not_implemented_error() {
    let physical = grid(&[4, 4]);
    let error = _create_device_mesh_for_nd_torus(&physical, &[2, 8]).unwrap_err();
    assert_eq!(error.class, SourceErrorClass::NotImplementedError);
    assert_eq!(
        error.message,
        "Failed to find assignment for logical_axis_index 1 of size 8 with remaining assignable mesh [4, 4]. The size of each axis in your logical mesh must be equal to the product of some subset of the physical mesh axis sizes. E.g. logical mesh (4, 16) is compatible with physical mesh 4x4x4 since 4=4 and 16=4x4. If you want to split physical axes, set  allow_split_physical_axes to True."
    );
}

#[test]
fn unsplit_can_delegate_infeasible_axis_to_split_helper() {
    let physical = grid(&[4, 4]);
    let (logical, assignment) =
        _create_device_mesh_for_nd_torus_with_options(&physical, &[2, 2, 4], true).unwrap();
    assert_eq!(logical.shape(), &[2, 2, 4]);
    assert_eq!(assignment.shape(), &[2, 3]);
}

#[test]
fn unsplit_candidate_products_keep_numpy_fixed_width_overflow() {
    let physical = grid_with_shape(&[0, 1 << 32, 1 << 32]);
    let logical = [BigInt::from(1_u8) << 64_u32];
    let error = _create_device_mesh_for_nd_torus(&physical, &logical).unwrap_err();
    assert_eq!(error.class, SourceErrorClass::NotImplementedError);
    assert!(
        error
            .message
            .contains("logical_axis_index 0 of size 18446744073709551616")
    );
}

#[test]
fn empty_trailing_dimension_short_circuits_length_and_first_handle() {
    let physical = grid_with_shape(&[0, 1 << 32, 1 << 32]);
    let transposed = physical.transpose(&[1, 2, 0]).unwrap();
    assert_eq!(transposed.shape(), &[1 << 32, 1 << 32, 0]);
    assert!(transposed.is_empty());
    assert_eq!(transposed.len(), 0);
    let error = match transposed.first_handle() {
        Ok(_) => panic!("empty grid unexpectedly had a first handle"),
        Err(error) => error,
    };
    assert_eq!(error.class, SourceErrorClass::IndexError);
    assert_eq!(
        error.message,
        "index 0 is out of bounds for axis 0 with size 0"
    );
}

#[test]
fn v7_priority_uses_core_axis_only_when_metadata_is_present() {
    let plain = grid(&[2, 2, 2, 2]);
    let (_, plain_assignment) = _create_device_mesh_for_nd_torus(&plain, &[2, 8]).unwrap();
    assert_eq!(plain_assignment[(3, 1)], 1);

    let v7 = DeviceGrid::from_vec(
        (0..16)
            .map(|id| Rc::new(Handle::with_kind(id, "TPU7x")))
            .collect(),
        &[2, 2, 2, 2],
    )
    .unwrap();
    let (_, v7_assignment) = _create_device_mesh_for_nd_torus(&v7, &[2, 8]).unwrap();
    assert_eq!(v7_assignment[(3, 1)], 2);
}

#[test]
fn v7_metadata_is_read_from_the_current_first_handle_after_gather_and_set() {
    let handles = (0..16)
        .map(|id| {
            Rc::new(if id == 0 {
                Handle::plain(id)
            } else {
                Handle::with_kind(id, "TPU7")
            })
        })
        .collect::<Vec<_>>();
    let physical = DeviceGrid::from_vec(handles, &[2, 2, 2, 2]).unwrap();
    let (_, before) = _create_device_mesh_for_nd_torus(&physical, &[2, 8]).unwrap();
    assert_eq!(before[(3, 1)], 1);

    let gathered = physical.gather_axis(0, &[1, 0]).unwrap();
    let (_, gathered_assignment) = _create_device_mesh_for_nd_torus(&gathered, &[2, 8]).unwrap();
    assert_eq!(gathered_assignment[(3, 1)], 2);

    physical
        .set(&[0, 0, 0, 0], Rc::new(Handle::with_kind(100, "TPU7x")))
        .unwrap();
    let (_, set_assignment) = _create_device_mesh_for_nd_torus(&physical, &[2, 8]).unwrap();
    assert_eq!(set_assignment[(3, 1)], 2);
}

#[test]
fn v7_metadata_getter_errors_propagate_and_empty_flat_zero_is_index_error() {
    let attribute_error_grid = DeviceGrid::from_vec(
        (0..16)
            .map(|id| {
                Rc::new(Handle {
                    id,
                    kind: Rc::new(RefCell::new(if id == 0 {
                        KindState::Error(
                            SourceErrorClass::AttributeError,
                            "device_kind is absent".to_owned(),
                        )
                    } else {
                        KindState::Missing
                    })),
                })
            })
            .collect(),
        &[2, 2, 2, 2],
    )
    .unwrap();
    let (_, attribute_assignment) =
        _create_device_mesh_for_nd_torus(&attribute_error_grid, &[2, 8]).unwrap();
    assert_eq!(attribute_assignment[(3, 1)], 1);

    let error_state = Rc::new(RefCell::new(KindState::Error(
        SourceErrorClass::RuntimeError,
        "device_kind getter failed".to_owned(),
    )));
    let error_grid = DeviceGrid::from_vec(
        (0..16)
            .map(|id| {
                Rc::new(if id == 0 {
                    Handle {
                        id,
                        kind: Rc::clone(&error_state),
                    }
                } else {
                    Handle::plain(id)
                })
            })
            .collect(),
        &[2, 2, 2, 2],
    )
    .unwrap();
    let error = _create_device_mesh_for_nd_torus(&error_grid, &[2, 8]).unwrap_err();
    assert_eq!(error.class, SourceErrorClass::RuntimeError);
    assert_eq!(error.message, "device_kind getter failed");

    let empty = DeviceGrid::<Rc<Handle>>::from_vec(Vec::new(), &[0, 2, 2, 2]).unwrap();
    let error = _create_device_mesh_for_nd_torus(&empty, &[1]).unwrap_err();
    assert_eq!(error.class, SourceErrorClass::IndexError);
    assert_eq!(
        error.message,
        "index 0 is out of bounds for axis 0 with size 0"
    );
}

struct ShapeMutatesKind {
    values: Vec<BigInt>,
    state: Rc<RefCell<KindState>>,
}

impl MeshShapeInput for ShapeMutatesKind {
    fn shape_len(&self) -> Result<usize, SourceError> {
        Ok(self.values.len())
    }

    fn shape_at(&self, index: usize) -> Result<BigInt, SourceError> {
        let value = self.values[index].clone();
        *self.state.borrow_mut() = KindState::Error(
            SourceErrorClass::RuntimeError,
            "device_kind getter failed after shape traversal".to_owned(),
        );
        Ok(value)
    }
}

#[test]
fn v7_metadata_getter_runs_after_initial_shape_traversal() {
    let state = Rc::new(RefCell::new(KindState::Kind("TPU7x".to_owned())));
    let first = Rc::new(Handle {
        id: 0,
        kind: Rc::clone(&state),
    });
    let handles = std::iter::once(first)
        .chain((1..16).map(|id| Rc::new(Handle::plain(id))))
        .collect::<Vec<_>>();
    let physical = DeviceGrid::from_vec(handles, &[2, 2, 2, 2]).unwrap();
    let shape = ShapeMutatesKind {
        values: vec![BigInt::from(2_u8), BigInt::from(8_u8)],
        state,
    };
    let error = _create_device_mesh_for_nd_torus(&physical, &shape).unwrap_err();
    assert_eq!(error.class, SourceErrorClass::RuntimeError);
    assert_eq!(
        error.message,
        "device_kind getter failed after shape traversal"
    );
}

#[test]
fn singleton_and_bigint_shapes_follow_normal_assignment_path() {
    let physical = grid(&[1, 1]);
    let logical_shape = [BigInt::from(1_u8), BigInt::from(1_u8)];
    let (logical, assignment) =
        _create_device_mesh_for_nd_torus(&physical, &logical_shape).unwrap();
    assert_eq!(logical.shape(), &[1, 1]);
    assert_eq!(assignment, expected_assignment(&[1, 1], &[&[0, 1], &[]]));
}

struct CountingShape {
    values: Vec<BigInt>,
    lengths: std::cell::Cell<usize>,
    accesses: std::cell::Cell<usize>,
}

fn grid_with_shape(shape: &[usize]) -> DeviceGrid<Rc<Handle>> {
    let len = shape.iter().product();
    DeviceGrid::from_vec(
        (0..len).map(|id| Rc::new(Handle::plain(id))).collect(),
        shape,
    )
    .unwrap()
}

struct ChangingRankShape {
    phase: std::cell::Cell<usize>,
}

impl MeshShapeInput for ChangingRankShape {
    fn shape_len(&self) -> Result<usize, SourceError> {
        let phase = self.phase.get();
        self.phase.set(phase + 1);
        Ok(if phase < 2 { 2 } else { 1 })
    }

    fn shape_at(&self, index: usize) -> Result<BigInt, SourceError> {
        if index >= 2 {
            return Err(SourceError::new(
                SourceErrorClass::IndexError,
                "shape index out of range",
            ));
        }
        Ok(BigInt::from(2_u8))
    }
}

impl MeshShapeInput for CountingShape {
    fn shape_len(&self) -> Result<usize, jax::_src::core::SourceError> {
        self.lengths.set(self.lengths.get() + 1);
        Ok(self.values.len())
    }

    fn shape_at(&self, index: usize) -> Result<BigInt, jax::_src::core::SourceError> {
        self.accesses.set(self.accesses.get() + 1);
        Ok(self.values[index].clone())
    }
}

#[test]
fn unsplit_reads_live_shape_once_for_assignment_and_again_for_reshape() {
    let physical = grid(&[2, 2]);
    let shape = CountingShape {
        values: vec![BigInt::from(2_u8), BigInt::from(2_u8)],
        lengths: std::cell::Cell::new(0),
        accesses: std::cell::Cell::new(0),
    };
    let _ = _create_device_mesh_for_nd_torus(&physical, &shape).unwrap();
    assert_eq!(shape.lengths.get(), 4);
    assert_eq!(shape.accesses.get(), 6);
}

#[test]
fn unsplit_changed_output_rank_reports_numpy_assignment_axis_error() {
    let physical = grid(&[2, 2]);
    let shape = ChangingRankShape {
        phase: std::cell::Cell::new(0),
    };
    let error = _create_device_mesh_for_nd_torus(&physical, &shape).unwrap_err();
    assert_eq!(error.class, SourceErrorClass::IndexError);
    assert_eq!(
        error.message,
        "index 1 is out of bounds for axis 1 with size 1"
    );
}

#[test]
fn unsplit_macros_bind_inputs_and_options_once() {
    let physical = grid(&[2, 2]);
    let shape = vec![2_usize, 2];
    let physical_calls = std::cell::Cell::new(0);
    let shape_calls = std::cell::Cell::new(0);
    let option_calls = std::cell::Cell::new(0);
    let (_, root_assignment) = jax::_create_device_mesh_for_nd_torus!(
        {
            physical_calls.set(physical_calls.get() + 1);
            &physical
        },
        {
            shape_calls.set(shape_calls.get() + 1);
            &shape
        },
        {
            option_calls.set(option_calls.get() + 1);
            false
        },
    )
    .unwrap();
    let (_, facade_assignment) =
        jax::macros::_src::mesh_utils::_create_device_mesh_for_nd_torus!(&physical, &shape)
            .unwrap();
    assert_eq!(root_assignment, facade_assignment);
    assert_eq!(physical_calls.get(), 1);
    assert_eq!(shape_calls.get(), 1);
    assert_eq!(option_calls.get(), 1);
}
