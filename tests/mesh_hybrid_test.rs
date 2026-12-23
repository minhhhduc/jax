use std::cell::Cell;
use std::sync::Arc;

use jax::_src::core::{SourceError, SourceErrorClass};
use jax::_src::mesh_utils::{
    CreateDeviceMeshInput, DeviceCoordsIter, DeviceGrid, DeviceInput, DeviceKindInput,
    DeviceMetadataInput, HybridDeviceMeshInput, MeshShapeInput, PhysicalCoordsIter,
    PhysicalCoreIter, PhysicalDeviceInput, PhysicalPlacementIter,
};
use num_bigint::BigInt;

#[derive(Clone, Debug)]
struct Device {
    id: usize,
    slice: usize,
    process: usize,
}

impl DeviceKindInput for Device {
    fn device_kind(&self) -> Result<Option<String>, SourceError> {
        Ok(None)
    }
}

struct Devices {
    values: Vec<Arc<Device>>,
    first_reads: Cell<usize>,
    key_reads: Cell<usize>,
    missing_key: bool,
    error_on_key_read: Option<usize>,
}

impl Devices {
    fn two_slices() -> Self {
        Self {
            values: (0..8)
                .map(|id| {
                    Arc::new(Device {
                        id,
                        slice: usize::from(id < 4),
                        process: usize::from(id >= 4),
                    })
                })
                .collect(),
            first_reads: Cell::new(0),
            key_reads: Cell::new(0),
            missing_key: false,
            error_on_key_read: None,
        }
    }

    fn one_slice() -> Self {
        let mut devices = Self::two_slices();
        for device in &mut devices.values {
            Arc::make_mut(device).slice = 0;
            Arc::make_mut(device).process = 0;
        }
        devices
    }

    fn small_two_slices() -> Self {
        let mut devices = Self::two_slices();
        devices.values.truncate(4);
        for (id, device) in devices.values.iter_mut().enumerate() {
            let device = Arc::make_mut(device);
            device.slice = usize::from(id >= 2);
            device.process = usize::from(id >= 2);
        }
        devices
    }
}

struct ChangingShape {
    probes: Cell<usize>,
}

struct StatefulMeshShape {
    probes: Cell<usize>,
}

impl MeshShapeInput for StatefulMeshShape {
    fn shape_len(&self) -> Result<usize, SourceError> {
        let probe = self.probes.get();
        self.probes.set(probe + 1);
        Ok(if probe == 0 { 1 } else { 3 })
    }

    fn shape_at(&self, index: usize) -> Result<BigInt, SourceError> {
        let values = if self.probes.get() == 1 {
            vec![BigInt::from(2_u8)]
        } else {
            vec![BigInt::from(1_u8), BigInt::from(1_u8), BigInt::from(2_u8)]
        };
        values.get(index).cloned().ok_or_else(|| {
            SourceError::new(SourceErrorClass::IndexError, "shape index out of range")
        })
    }
}

impl MeshShapeInput for ChangingShape {
    fn shape_len(&self) -> Result<usize, SourceError> {
        let probe = self.probes.get();
        self.probes.set(probe + 1);
        if probe == 0 {
            Ok(2)
        } else {
            Err(SourceError::new(
                SourceErrorClass::ProviderError,
                "dcn shape provider failed during reshape",
            ))
        }
    }

    fn shape_at(&self, index: usize) -> Result<BigInt, SourceError> {
        [BigInt::from(2_u8), BigInt::from(1_u8)]
            .get(index)
            .cloned()
            .ok_or_else(|| {
                SourceError::new(SourceErrorClass::IndexError, "shape index out of range")
            })
    }
}

impl DeviceInput<Arc<Device>> for Devices {
    fn device_len(&self) -> Result<usize, SourceError> {
        Ok(self.values.len())
    }

    fn as_device_grid(&self) -> Result<DeviceGrid<Arc<Device>>, SourceError> {
        DeviceGrid::from_vec(self.values.clone(), &[self.values.len()])
    }
}

impl DeviceMetadataInput<Arc<Device>> for Devices {
    fn coordinates(&self) -> Result<DeviceCoordsIter<'_>, SourceError> {
        Ok(Box::new(
            self.values
                .iter()
                .map(|_| Ok(Some(vec![0.into(), 0.into(), 0.into()]))),
        ))
    }

    fn capture_devices(&self) -> Result<Vec<Arc<Device>>, SourceError> {
        Ok(self.values.clone())
    }

    fn coordinates_for_devices<'a>(
        &'a self,
        devices: &'a [Arc<Device>],
    ) -> Result<DeviceCoordsIter<'a>, SourceError> {
        Ok(Box::new(
            devices
                .iter()
                .map(|_| Ok(Some(vec![0.into(), 0.into(), 0.into()]))),
        ))
    }

    fn device_len(&self) -> Result<usize, SourceError> {
        Ok(self.values.len())
    }

    fn as_device_grid_in_order(
        &self,
        devices: &[Arc<Device>],
    ) -> Result<DeviceGrid<Arc<Device>>, SourceError> {
        DeviceGrid::from_vec(devices.to_vec(), &[devices.len()])
    }
}

impl PhysicalDeviceInput<Arc<Device>> for Devices {
    fn first_device_kind(&self) -> Result<String, SourceError> {
        Ok(String::new())
    }

    fn physical_coordinates(&self) -> Result<PhysicalCoordsIter<'_>, SourceError> {
        Ok(Box::new(
            self.values
                .iter()
                .map(|_| Ok(vec![0.into(), 0.into(), 0.into()])),
        ))
    }

    fn physical_core_on_chip(&self) -> Result<PhysicalCoreIter<'_>, SourceError> {
        Ok(Box::new(self.values.iter().map(|_| Ok(BigInt::from(0_u8)))))
    }

    fn physical_placements(&self) -> Result<PhysicalPlacementIter<'_, Arc<Device>>, SourceError> {
        Ok(Box::new(self.values.iter().cloned().map(Ok)))
    }

    fn physical_coordinates_for_device(
        &self,
        _device: &Arc<Device>,
    ) -> Result<Vec<BigInt>, SourceError> {
        Ok(vec![0.into(), 0.into(), 0.into()])
    }

    fn physical_core_on_chip_for_device(
        &self,
        _device: &Arc<Device>,
    ) -> Result<BigInt, SourceError> {
        Ok(0.into())
    }

    fn physical_core_for_device(&self, _device: &Arc<Device>) -> Result<BigInt, SourceError> {
        Ok(0.into())
    }

    fn physical_device_repr(&self, device: &Arc<Device>) -> Result<String, SourceError> {
        Ok(format!("Device({})", device.id))
    }

    fn physical_device_representations(&self) -> Result<Vec<String>, SourceError> {
        self.values
            .iter()
            .map(|device| self.physical_device_repr(device))
            .collect()
    }
}

impl CreateDeviceMeshInput<Arc<Device>> for Devices {
    fn last_device(&self) -> Result<Arc<Device>, SourceError> {
        self.values.last().cloned().ok_or_else(|| {
            SourceError::new(SourceErrorClass::IndexError, "list index out of range")
        })
    }

    fn device_platform(&self, _device: &Arc<Device>) -> Result<String, SourceError> {
        Ok("cpu".to_owned())
    }

    fn device_id(&self, device: &Arc<Device>) -> Result<BigInt, SourceError> {
        Ok(BigInt::from(device.id))
    }
}

impl HybridDeviceMeshInput<Arc<Device>> for Devices {
    fn first_device(&self) -> Result<Arc<Device>, SourceError> {
        self.first_reads.set(self.first_reads.get() + 1);
        self.values.first().cloned().ok_or_else(|| {
            SourceError::new(SourceErrorClass::IndexError, "list index out of range")
        })
    }

    fn hybrid_granule_key(
        &self,
        device: &Arc<Device>,
        process_is_granule: bool,
    ) -> Result<BigInt, SourceError> {
        let read = self.key_reads.get();
        self.key_reads.set(read + 1);
        if let Some(error_at) = self.error_on_key_read
            && read == error_at
        {
            return Err(SourceError::new(
                SourceErrorClass::ProviderError,
                "granule getter failed",
            ));
        }
        if self.missing_key {
            return Err(SourceError::new(
                SourceErrorClass::AttributeError,
                "slice_index missing",
            ));
        }
        Ok(BigInt::from(if process_is_granule {
            device.process
        } else {
            device.slice
        }))
    }
}

fn ids(mesh: &DeviceGrid<Arc<Device>>) -> Vec<usize> {
    mesh.to_vec()
        .unwrap()
        .into_iter()
        .map(|device| device.id)
        .collect()
}

#[test]
fn hybrid_groups_sorts_granules_and_assembles_block_shape() {
    let devices = Devices::two_slices();
    let mesh = jax::experimental::mesh_utils::create_hybrid_device_mesh(
        &[2_usize, 2],
        &[2_usize, 1],
        &devices,
        false,
        true,
        false,
    )
    .unwrap();
    assert_eq!(mesh.shape(), &[4, 2]);
    assert_eq!(ids(&mesh), [4, 5, 6, 7, 0, 1, 2, 3]);
}

#[test]
fn hybrid_preserves_insertion_order_when_sorting_is_disabled() {
    let devices = Devices::two_slices();
    let mesh = jax::experimental::mesh_utils::create_hybrid_device_mesh(
        &[2_usize, 2],
        &[2_usize, 1],
        &devices,
        true,
        false,
        false,
    )
    .unwrap();
    assert_eq!(ids(&mesh), [0, 1, 2, 3, 4, 5, 6, 7]);
}

#[test]
fn hybrid_pads_leading_axes_for_inner_rank_one() {
    let devices = Devices::two_slices();
    let mesh = jax::experimental::mesh_utils::create_hybrid_device_mesh(
        &[4_usize],
        &[2_usize, 1],
        &devices,
        false,
        true,
        false,
    )
    .unwrap();
    assert_eq!(mesh.shape(), &[2, 4]);
}

#[test]
fn hybrid_concatenates_inner_rank_two_along_trailing_axis() {
    let devices = Devices::two_slices();
    let mesh = jax::experimental::mesh_utils::create_hybrid_device_mesh(
        &[2_usize, 2],
        &[2_usize],
        &devices,
        false,
        true,
        false,
    )
    .unwrap();
    assert_eq!(mesh.shape(), &[2, 4]);
    assert_eq!(ids(&mesh), [4, 5, 0, 1, 6, 7, 2, 3]);
}

#[test]
fn hybrid_uses_maximum_rank_across_all_granule_meshes() {
    let devices = Devices::small_two_slices();
    let shape = StatefulMeshShape {
        probes: Cell::new(0),
    };
    let mesh = jax::experimental::mesh_utils::create_hybrid_device_mesh(
        &shape,
        &[2_usize],
        &devices,
        false,
        true,
        false,
    )
    .unwrap();
    assert_eq!(mesh.shape(), &[1, 1, 4]);
}

#[test]
fn hybrid_rank_zero_dcn_returns_the_single_granule_mesh() {
    let devices = Devices::one_slice();
    let mesh = jax::experimental::mesh_utils::create_hybrid_device_mesh(
        &[8_usize],
        &[] as &[usize],
        &devices,
        false,
        true,
        false,
    )
    .unwrap();
    assert_eq!(mesh.shape(), &[8]);
    assert_eq!(ids(&mesh), (0..8).collect::<Vec<_>>());
}

#[test]
fn hybrid_reports_dcn_mismatch_using_source_shape() {
    let devices = Devices::two_slices();
    let error = jax::experimental::mesh_utils::create_hybrid_device_mesh(
        &[2_usize, 2],
        &vec![3_usize, 1],
        &devices,
        false,
        true,
        false,
    )
    .unwrap_err();
    assert_eq!(error.class, SourceErrorClass::ValueError);
    assert_eq!(
        error.message,
        "Number of slices 2 must equal the product of dcn_mesh_shape [3, 1]"
    );
}

#[test]
fn hybrid_suppresses_only_first_attribute_error() {
    let mut devices = Devices::two_slices();
    devices.missing_key = true;
    let error = jax::experimental::mesh_utils::create_hybrid_device_mesh(
        &[2_usize, 2],
        &[2_usize, 1],
        &devices,
        false,
        true,
        false,
    )
    .unwrap_err();
    assert_eq!(error.class, SourceErrorClass::ValueError);
    assert!(
        error
            .message
            .contains("does not have attribute slice_index")
    );
    assert_eq!(devices.first_reads.get(), 2);
}

#[test]
fn hybrid_propagates_later_granule_provider_error() {
    let mut devices = Devices::two_slices();
    devices.error_on_key_read = Some(2);
    let error = jax::experimental::mesh_utils::create_hybrid_device_mesh(
        &[2_usize, 2],
        &[2_usize, 1],
        &devices,
        false,
        true,
        false,
    )
    .unwrap_err();
    assert_eq!(error.class, SourceErrorClass::ProviderError);
    assert_eq!(error.message, "granule getter failed");
}

#[test]
fn hybrid_granule_failure_precedes_deferred_dcn_reshape_probe() {
    let devices = Devices::two_slices();
    let shape = ChangingShape {
        probes: Cell::new(0),
    };
    let error = jax::experimental::mesh_utils::create_hybrid_device_mesh(
        &[2_usize, 2],
        &shape,
        &devices,
        false,
        true,
        false,
    )
    .unwrap_err();
    assert_eq!(error.class, SourceErrorClass::ProviderError);
    assert_eq!(error.message, "dcn shape provider failed during reshape");
    assert_eq!(shape.probes.get(), 2);
}

#[test]
fn hybrid_macro_forwards_inputs_once() {
    let devices = Devices::two_slices();
    let mesh = jax::macros::_src::mesh_utils::create_hybrid_device_mesh!(
        [2_usize, 2],
        [2_usize, 1],
        devices,
    )
    .unwrap();
    assert_eq!(mesh.shape(), &[4, 2]);
}
