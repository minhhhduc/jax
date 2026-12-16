use std::sync::{Arc, Mutex};

use jax::_src::core::{SourceError, SourceErrorClass};
use jax::_src::mesh_utils::{
    _create_device_mesh_for_nd_torus_splitting_axes, DeviceGrid, MeshShapeInput,
};
use num_bigint::BigInt;

fn grid(shape: &[usize]) -> (DeviceGrid<Arc<usize>>, Vec<Arc<usize>>) {
    let devices = (0..shape.iter().product())
        .map(Arc::new)
        .collect::<Vec<_>>();
    (
        DeviceGrid::from_vec(devices.clone(), shape).unwrap(),
        devices,
    )
}

fn expected_assignment(rows: &[&[i64]]) -> ndarray::Array2<i64> {
    let columns = rows.first().map_or(0, |row| row.len());
    ndarray::Array2::from_shape_vec(
        (rows.len(), columns),
        rows.iter().flat_map(|row| row.iter().copied()).collect(),
    )
    .unwrap()
}

#[test]
fn split_assignment_matches_upstream_cases_and_preserves_device_identity() {
    let cases = [
        (
            &[4, 4, 4][..],
            &[2, 1, 32][..],
            &[&[1, 1, 4][..], &[1, 1, 4], &[2, 1, 2]][..],
        ),
        (
            &[4, 4, 4][..],
            &[8, 8, 1][..],
            &[&[1, 4, 1][..], &[2, 2, 1], &[4, 1, 1]][..],
        ),
        (
            &[4, 4, 8][..],
            &[2, 2, 8, 4][..],
            &[&[1, 1, 1, 4][..], &[2, 2, 1, 1], &[1, 1, 8, 1]][..],
        ),
        (
            &[4, 4, 8][..],
            &[2, 4, 1, 16][..],
            &[&[1, 1, 1, 4][..], &[1, 1, 1, 4], &[2, 4, 1, 1]][..],
        ),
        (
            &[4, 8, 8][..],
            &[1, 128, 2][..],
            &[&[1, 2, 2][..], &[1, 8, 1], &[1, 8, 1]][..],
        ),
        (
            &[8, 8][..],
            &[2, 1, 32, 1][..],
            &[&[1, 1, 8, 1][..], &[2, 1, 4, 1]][..],
        ),
    ];

    for (physical_shape, logical_shape, expected_rows) in cases {
        let (physical, devices) = grid(physical_shape);
        let (logical, assignment) =
            _create_device_mesh_for_nd_torus_splitting_axes(&physical, logical_shape).unwrap();
        assert_eq!(logical.shape(), logical_shape);
        assert_eq!(assignment, expected_assignment(expected_rows));

        let logical_devices = logical.to_vec().unwrap();
        assert_eq!(logical_devices.len(), devices.len());
        assert!(
            logical_devices
                .iter()
                .all(|device| { devices.iter().any(|source| Arc::ptr_eq(source, device)) })
        );
    }
}

#[test]
fn split_assignment_rejects_device_count_mismatch_before_enumeration() {
    let (physical, _) = grid(&[4, 4]);
    let error =
        _create_device_mesh_for_nd_torus_splitting_axes(&physical, &[2_usize, 2, 2]).unwrap_err();
    assert_eq!(error.class, SourceErrorClass::ValueError);
    assert_eq!(
        error.message,
        "The number of devices in physical mesh (4, 4) does not match the number of devices in logical mesh (2, 2, 2)."
    );
}

#[test]
fn split_assignment_preserves_object_product_for_wide_shape_values() {
    let (physical, _) = grid(&[0]);
    let wide = BigInt::from(1_u8) << 100;
    let error =
        _create_device_mesh_for_nd_torus_splitting_axes(&physical, &vec![wide, BigInt::from(0_u8)])
            .unwrap_err();
    assert_eq!(error.class, SourceErrorClass::AssertionError);
}

struct TwoPhaseShape {
    first_values: Vec<BigInt>,
    second_values: Option<Vec<BigInt>>,
    events: Arc<Mutex<Vec<String>>>,
    calls: Mutex<usize>,
    fail_second: bool,
}

impl TwoPhaseShape {
    fn new(
        events: Arc<Mutex<Vec<String>>>,
        first_values: &[i64],
        second_values: Option<&[i64]>,
        fail_second: bool,
    ) -> Self {
        Self {
            first_values: first_values.iter().copied().map(BigInt::from).collect(),
            second_values: second_values
                .map(|values| values.iter().copied().map(BigInt::from).collect()),
            events,
            calls: Mutex::new(0),
            fail_second,
        }
    }
}

impl MeshShapeInput for TwoPhaseShape {
    fn shape_len(&self) -> Result<usize, SourceError> {
        Ok(self.first_values.len())
    }

    fn shape_at(&self, index: usize) -> Result<BigInt, SourceError> {
        self.first_values.get(index).cloned().ok_or_else(|| {
            SourceError::new(SourceErrorClass::IndexError, "shape index out of range")
        })
    }

    fn shape_values(&self) -> Result<Vec<BigInt>, SourceError> {
        let mut calls = self.calls.lock().unwrap();
        *calls += 1;
        let call = *calls;
        drop(calls);
        self.events.lock().unwrap().push(format!("values{call}"));

        match call {
            1 => Ok(self.first_values.clone()),
            2 if self.fail_second => Err(SourceError::new(
                SourceErrorClass::ProviderError,
                "logical mesh tuple provider failed",
            )),
            2 => self.second_values.clone().ok_or_else(|| {
                SourceError::new(
                    SourceErrorClass::ProviderError,
                    "missing logical mesh tuple values",
                )
            }),
            _ => Err(SourceError::new(
                SourceErrorClass::ProviderError,
                "logical mesh shape provider called too many times",
            )),
        }
    }
}

#[test]
fn split_assignment_reads_provider_again_for_logical_tuple() {
    let (physical, _) = grid(&[4, 4]);
    let events = Arc::new(Mutex::new(Vec::new()));
    let provider = TwoPhaseShape::new(Arc::clone(&events), &[2, 2, 4], Some(&[1, 4, 4]), false);
    let (logical, _) =
        _create_device_mesh_for_nd_torus_splitting_axes(&physical, &provider).unwrap();
    assert_eq!(logical.shape(), &[1, 4, 4]);
    assert_eq!(&*events.lock().unwrap(), &["values1", "values2"]);
}

#[test]
fn split_assignment_preserves_second_provider_failure_order() {
    let (physical, _) = grid(&[4, 4]);
    let events = Arc::new(Mutex::new(Vec::new()));
    let provider = TwoPhaseShape::new(Arc::clone(&events), &[2, 2, 4], None, true);
    let error = _create_device_mesh_for_nd_torus_splitting_axes(&physical, &provider).unwrap_err();
    assert_eq!(error.class, SourceErrorClass::ProviderError);
    assert_eq!(error.message, "logical mesh tuple provider failed");
    assert_eq!(&*events.lock().unwrap(), &["values1", "values2"]);
}

#[test]
fn split_assignment_mismatch_does_not_read_logical_tuple_again() {
    let (physical, _) = grid(&[4, 4]);
    let events = Arc::new(Mutex::new(Vec::new()));
    let provider = TwoPhaseShape::new(Arc::clone(&events), &[2, 2, 2], None, true);
    let error = _create_device_mesh_for_nd_torus_splitting_axes(&physical, &provider).unwrap_err();
    assert_eq!(error.class, SourceErrorClass::ValueError);
    assert_eq!(
        error.message,
        "The number of devices in physical mesh (4, 4) does not match the number of devices in logical mesh (2, 2, 2)."
    );
    assert_eq!(&*events.lock().unwrap(), &["values1"]);
}

#[test]
fn split_assignment_uses_list_repr_for_vector_logical_shape() {
    let (physical, _) = grid(&[4, 4]);
    let error = _create_device_mesh_for_nd_torus_splitting_axes(&physical, &vec![2_usize, 2, 2])
        .unwrap_err();
    assert_eq!(error.class, SourceErrorClass::ValueError);
    assert_eq!(
        error.message,
        "The number of devices in physical mesh (4, 4) does not match the number of devices in logical mesh [2, 2, 2]."
    );
}

#[test]
fn split_assignment_uses_python_singleton_tuple_repr() {
    let (physical, _) = grid(&[4]);
    let error = _create_device_mesh_for_nd_torus_splitting_axes(&physical, &[2_usize]).unwrap_err();
    assert_eq!(error.class, SourceErrorClass::ValueError);
    assert_eq!(
        error.message,
        "The number of devices in physical mesh (4,) does not match the number of devices in logical mesh (2,)."
    );
}

#[test]
fn split_assignment_macros_evaluate_each_input_once() {
    let (physical, _) = grid(&[4, 4]);
    let logical_shape = vec![2_usize, 2, 4];
    let mut calls = 0;
    let (root_mesh, root_assignment) = jax::_create_device_mesh_for_nd_torus_splitting_axes!(
        {
            calls += 1;
            &physical
        },
        {
            calls += 1;
            &logical_shape
        },
    )
    .unwrap();
    assert_eq!(calls, 2);

    let (facade_mesh, facade_assignment) =
        jax::macros::_src::mesh_utils::_create_device_mesh_for_nd_torus_splitting_axes!(
            {
                calls += 1;
                &physical
            },
            {
                calls += 1;
                &logical_shape
            },
        )
        .unwrap();
    assert_eq!(calls, 4);
    assert_eq!(root_mesh.to_vec().unwrap(), facade_mesh.to_vec().unwrap());
    assert_eq!(root_assignment, facade_assignment);
}
