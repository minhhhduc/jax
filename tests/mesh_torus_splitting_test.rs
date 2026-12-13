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
        "The number of devices in physical mesh (4,4) does not match the number of devices in logical mesh (2,2,2)."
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

#[derive(Clone)]
struct ShapeProvider {
    values: Vec<BigInt>,
    events: Arc<Mutex<Vec<String>>>,
    fail_at: Option<usize>,
}

impl MeshShapeInput for ShapeProvider {
    fn shape_len(&self) -> Result<usize, SourceError> {
        self.events.lock().unwrap().push("len".to_owned());
        Ok(self.values.len())
    }

    fn shape_at(&self, index: usize) -> Result<BigInt, SourceError> {
        self.events.lock().unwrap().push(format!("at{index}"));
        if self.fail_at == Some(index) {
            return Err(SourceError::new(
                SourceErrorClass::ProviderError,
                "logical mesh shape provider failed",
            ));
        }
        self.values.get(index).cloned().ok_or_else(|| {
            SourceError::new(SourceErrorClass::IndexError, "shape index out of range")
        })
    }
}

#[test]
fn split_assignment_caches_provider_shape_and_preserves_failure_order() {
    let (physical, _) = grid(&[4, 4]);
    let events = Arc::new(Mutex::new(Vec::new()));
    let provider = ShapeProvider {
        values: vec![BigInt::from(2_u8), BigInt::from(2_u8), BigInt::from(4_u8)],
        events: Arc::clone(&events),
        fail_at: None,
    };
    let (logical, _) =
        _create_device_mesh_for_nd_torus_splitting_axes(&physical, &provider).unwrap();
    assert_eq!(logical.shape(), &[2, 2, 4]);
    assert_eq!(&*events.lock().unwrap(), &["len", "at0", "at1", "at2"]);

    let events = Arc::new(Mutex::new(Vec::new()));
    let provider = ShapeProvider {
        values: vec![BigInt::from(2_u8), BigInt::from(2_u8)],
        events: Arc::clone(&events),
        fail_at: Some(1),
    };
    let error = _create_device_mesh_for_nd_torus_splitting_axes(&physical, &provider).unwrap_err();
    assert_eq!(error.class, SourceErrorClass::ProviderError);
    assert_eq!(error.message, "logical mesh shape provider failed");
    assert_eq!(&*events.lock().unwrap(), &["len", "at0", "at1"]);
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
