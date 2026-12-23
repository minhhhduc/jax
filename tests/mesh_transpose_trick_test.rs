use std::sync::{Arc, Mutex};

use jax::_src::core::{SourceError, SourceErrorClass};
use jax::_src::mesh_utils::{_TRANSPOSE_TRICKS, _transpose_trick, DeviceGrid, MeshShapeInput};
use num_bigint::BigInt;

fn grid(shape: &[usize]) -> DeviceGrid<Arc<usize>> {
    let devices = (0..shape.iter().product())
        .map(Arc::new)
        .collect::<Vec<_>>();
    DeviceGrid::from_vec(devices, shape).unwrap()
}

#[test]
fn every_literal_topology_and_shape_uses_the_table_permutation_and_view() {
    for (topology, mesh_shapes) in _TRANSPOSE_TRICKS {
        let physical = grid(topology);
        for (mesh_shape, transpose) in *mesh_shapes {
            let result = _transpose_trick(&physical, mesh_shape).unwrap();
            assert_eq!(result.storage_id(), physical.storage_id());
            assert_eq!(result.shape(), *topology);

            let values = result.to_vec().unwrap();
            let expected = if *transpose == [0, 1, 2] {
                (0..values.len()).collect::<Vec<_>>()
            } else {
                let mut expected = Vec::with_capacity(values.len());
                for x in 0..topology[0] {
                    for z in 0..topology[2] {
                        for y in 0..topology[1] {
                            expected.push(x * topology[1] * topology[2] + y * topology[2] + z);
                        }
                    }
                }
                expected
            };
            assert_eq!(
                values.iter().map(|value| **value).collect::<Vec<_>>(),
                expected
            );
        }
    }
}

#[test]
fn trivial_mesh_shape_dimensions_are_filtered_without_changing_topology_view() {
    let physical = grid(&[4, 8, 8]);
    let result = _transpose_trick(&physical, &[1_usize, 64, 4, 1]).unwrap();
    assert_eq!(result.storage_id(), physical.storage_id());
    assert_eq!(result.shape(), &[4, 8, 8]);
    assert_eq!(
        result.get(&[0, 0, 1]).unwrap(),
        physical.get(&[0, 1, 0]).unwrap()
    );
}

#[test]
fn unsupported_topology_and_shape_preserve_source_diagnostics() {
    let topology_error = _transpose_trick(&grid(&[4, 4, 8]), &[1_usize, 16, 8]).unwrap_err();
    assert_eq!(topology_error.class, SourceErrorClass::ValueError);
    assert_eq!(
        topology_error.message,
        "create_device_mesh cannot create contiguous submeshes for physical mesh topology (4, 4, 8)"
    );

    let shape_error = _transpose_trick(&grid(&[4, 8, 8]), &[1_usize, 128, 2]).unwrap_err();
    assert_eq!(shape_error.class, SourceErrorClass::ValueError);
    assert_eq!(
        shape_error.message,
        "create_device_mesh cannot create contiguous submeshes for mesh_shape (1, 128, 2) and physical mesh topology (4, 8, 8). Available mesh_shapes: [(64, 4), (4, 64)]"
    );
}

#[derive(Clone)]
struct ShapeProvider {
    events: Arc<Mutex<Vec<&'static str>>>,
}

impl MeshShapeInput for ShapeProvider {
    fn shape_len(&self) -> Result<usize, SourceError> {
        self.events.lock().unwrap().push("len");
        Err(SourceError::new(
            SourceErrorClass::ProviderError,
            "mesh shape provider failed",
        ))
    }

    fn shape_at(&self, _index: usize) -> Result<BigInt, SourceError> {
        unreachable!("shape_at must not run after shape_len fails")
    }
}

#[test]
fn shape_conversion_precedes_topology_validation() {
    let events = Arc::new(Mutex::new(Vec::new()));
    let error = _transpose_trick(
        &grid(&[4, 4, 8]),
        &ShapeProvider {
            events: Arc::clone(&events),
        },
    )
    .unwrap_err();
    assert_eq!(error.class, SourceErrorClass::ProviderError);
    assert_eq!(error.message, "mesh shape provider failed");
    assert_eq!(&*events.lock().unwrap(), &["len"]);
}

#[test]
fn root_and_facade_macros_evaluate_each_input_once() {
    let physical = grid(&[4, 4, 4]);
    let logical_shape = vec![1_usize, 16, 4];
    let mut calls = 0;
    let root = jax::_transpose_trick!(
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

    let facade = jax::macros::_src::mesh_utils::_transpose_trick!(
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
    assert_eq!(root.to_vec().unwrap(), facade.to_vec().unwrap());
}
