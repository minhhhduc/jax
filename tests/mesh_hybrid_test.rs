use std::cell::Cell;
use std::sync::Arc;

use jax::_src::core::{SourceError, SourceErrorClass};
use jax::_src::mesh_utils::{
    CreateDeviceMeshInput, DeviceCoordsIter, DeviceGrid, DeviceInput, DeviceKindInput,
    DeviceMetadataInput, HybridDeviceMeshInput, PhysicalCoordsIter, PhysicalCoreIter,
    PhysicalDeviceInput, PhysicalPlacementIter,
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
            key_reads: Cell::new(0),
            missing_key: false,
            error_on_key_read: None,
        }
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
    fn hybrid_granule_key(
        &self,
        device: &Arc<Device>,
        process_is_granule: bool,
    ) -> Result<Option<BigInt>, SourceError> {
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
            return Ok(None);
        }
        Ok(Some(BigInt::from(if process_is_granule {
            device.process
        } else {
            device.slice
        })))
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
