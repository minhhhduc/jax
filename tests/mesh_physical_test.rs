use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::Arc;

use jax::_src::core::{SourceError, SourceErrorClass};
use jax::_src::mesh_utils::{
    _7x_create_device_mesh, _get_physical_tpu_mesh, DeviceGrid, DeviceInput, PhysicalCoordsIter,
    PhysicalCoreIter, PhysicalDeviceInput, PhysicalPlacementIter,
};
use num_bigint::BigInt;

#[derive(Debug)]
struct Device {
    id: usize,
}

struct PhysicalDevices {
    devices: Vec<Arc<Device>>,
    coordinates: Vec<Vec<BigInt>>,
    cores: Vec<BigInt>,
    kind: String,
    log: Rc<RefCell<Vec<String>>>,
    core_pass: Cell<usize>,
    compare_error_at: Option<usize>,
    placement_coordinates: Option<Vec<Vec<BigInt>>>,
    placement_core_error_at: Option<usize>,
}

impl PhysicalDevices {
    fn new(kind: &str, coordinates: Vec<Vec<BigInt>>, cores: Vec<BigInt>) -> Self {
        let devices = (0..coordinates.len())
            .map(|id| Arc::new(Device { id }))
            .collect();
        Self {
            devices,
            coordinates,
            cores,
            kind: kind.to_owned(),
            log: Rc::new(RefCell::new(Vec::new())),
            core_pass: Cell::new(0),
            compare_error_at: None,
            placement_coordinates: None,
            placement_core_error_at: None,
        }
    }

    fn with_compare_error(mut self, index: usize) -> Self {
        self.compare_error_at = Some(index);
        self
    }

    fn with_placement_coordinates(mut self, coordinates: Vec<Vec<BigInt>>) -> Self {
        self.placement_coordinates = Some(coordinates);
        self
    }

    fn with_placement_core_error(mut self, index: usize) -> Self {
        self.placement_core_error_at = Some(index);
        self
    }
}

impl<D: Clone> DeviceInput<D> for PhysicalDevices
where
    PhysicalDevices: CloneDeviceValues<D>,
{
    fn device_len(&self) -> Result<usize, SourceError> {
        self.log.borrow_mut().push("len".to_owned());
        Ok(self.devices.len())
    }

    fn as_device_grid(&self) -> Result<DeviceGrid<D>, SourceError> {
        self.log.borrow_mut().push("as_grid".to_owned());
        DeviceGrid::from_vec(self.clone_device_values(), &[self.devices.len()])
    }
}

trait CloneDeviceValues<D> {
    fn clone_device_values(&self) -> Vec<D>;
}

impl CloneDeviceValues<Arc<Device>> for PhysicalDevices {
    fn clone_device_values(&self) -> Vec<Arc<Device>> {
        self.devices.clone()
    }
}

impl PhysicalDeviceInput<Arc<Device>> for PhysicalDevices {
    fn first_device_kind(&self) -> Result<String, SourceError> {
        self.log.borrow_mut().push("kind".to_owned());
        Ok(self.kind.clone())
    }

    fn physical_coordinates(&self) -> Result<PhysicalCoordsIter<'_>, SourceError> {
        self.log.borrow_mut().push("coords".to_owned());
        let coordinates = self.coordinates.clone();
        Ok(Box::new(coordinates.into_iter().map(Ok)))
    }

    fn physical_core_on_chip(&self) -> Result<PhysicalCoreIter<'_>, SourceError> {
        let pass = self.core_pass.get();
        self.core_pass.set(pass + 1);
        self.log.borrow_mut().push(format!("core:{pass}"));
        let cores = self.cores.clone();
        Ok(Box::new(cores.into_iter().map(Ok)))
    }

    fn physical_placements(&self) -> Result<PhysicalPlacementIter<'_, Arc<Device>>, SourceError> {
        self.log.borrow_mut().push("placement".to_owned());
        let devices = self.devices.clone();
        Ok(Box::new(devices.into_iter().map(Ok)))
    }

    fn physical_coordinates_for_device(
        &self,
        device: &Arc<Device>,
    ) -> Result<Vec<BigInt>, SourceError> {
        self.log
            .borrow_mut()
            .push(format!("coords_for:{}", device.id));
        self.placement_coordinates
            .as_ref()
            .unwrap_or(&self.coordinates)
            .get(device.id)
            .cloned()
            .ok_or_else(|| SourceError::new(SourceErrorClass::IndexError, "coordinate index"))
    }

    fn physical_core_on_chip_for_device(
        &self,
        device: &Arc<Device>,
    ) -> Result<BigInt, SourceError> {
        self.log
            .borrow_mut()
            .push(format!("core_for:{}", device.id));
        if self.placement_core_error_at == Some(device.id) {
            return Err(SourceError::new(
                SourceErrorClass::ProviderError,
                format!("placement core failure at {}", device.id),
            ));
        }
        self.cores
            .get(device.id)
            .cloned()
            .ok_or_else(|| SourceError::new(SourceErrorClass::IndexError, "core index"))
    }

    fn physical_core_for_device(&self, device: &Arc<Device>) -> Result<BigInt, SourceError> {
        self.log
            .borrow_mut()
            .push(format!("core_repeat:{}", device.id));
        self.cores
            .get(device.id)
            .cloned()
            .ok_or_else(|| SourceError::new(SourceErrorClass::IndexError, "core index"))
    }

    fn physical_device_repr(&self, device: &Arc<Device>) -> Result<String, SourceError> {
        Ok(format!("Device({})", device.id))
    }

    fn physical_device_representations(&self) -> Result<Vec<String>, SourceError> {
        self.log.borrow_mut().push("repr".to_owned());
        Ok(self
            .devices
            .iter()
            .map(|device| format!("Device({})", device.id))
            .collect())
    }

    fn physical_compare_none(&self, device: &Arc<Device>) -> Result<bool, SourceError> {
        self.log.borrow_mut().push(format!("compare:{}", device.id));
        if self.compare_error_at == Some(device.id) {
            return Err(SourceError::new(
                SourceErrorClass::ProviderError,
                format!("comparison failure at {}", device.id),
            ));
        }
        Ok(false)
    }
}

fn grid_coordinates(shape: [usize; 3], core_count: usize) -> (Vec<Vec<BigInt>>, Vec<BigInt>) {
    let mut coordinates = Vec::new();
    let mut cores = Vec::new();
    for z in 0..shape[2] {
        for y in 0..shape[1] {
            for x in 0..shape[0] {
                for core in 0..core_count {
                    coordinates.push(vec![BigInt::from(x), BigInt::from(y), BigInt::from(z)]);
                    cores.push(BigInt::from(core));
                }
            }
        }
    }
    (coordinates, cores)
}

fn ids(mesh: &DeviceGrid<Arc<Device>>) -> Vec<usize> {
    mesh.to_vec()
        .unwrap()
        .into_iter()
        .map(|device| device.id)
        .collect()
}

#[test]
fn physical_branches_preserve_shape_and_identity() {
    let (coordinates, cores) = grid_coordinates([2, 2, 1], 2);
    let v2 = PhysicalDevices::new("TPU v2", coordinates, cores);
    let mesh = _get_physical_tpu_mesh(&v2).unwrap();
    assert_eq!(mesh.shape(), &[2, 2, 2]);
    assert_eq!(ids(&mesh).len(), 8);
    assert!(v2.log.borrow().starts_with(&[
        "kind".to_owned(),
        "coords".to_owned(),
        "core:0".to_owned(),
        "core:1".to_owned(),
        "len".to_owned(),
        "placement".to_owned(),
    ]));

    let (coordinates, cores) = grid_coordinates([2, 2, 2], 2);
    let v5p = PhysicalDevices::new("TPU v5p", coordinates, cores);
    let mesh = _get_physical_tpu_mesh(&v5p).unwrap();
    assert_eq!(mesh.shape(), &[2, 2, 2, 2]);
    assert_eq!(ids(&mesh).len(), 16);

    let (coordinates, cores) = grid_coordinates([2, 2, 1], 1);
    let ordinary = PhysicalDevices::new("TPU v4", coordinates, cores);
    let mesh = _get_physical_tpu_mesh(&ordinary).unwrap();
    assert_eq!(mesh.shape(), &[2, 2, 1]);
    assert_eq!(ids(&mesh), vec![0, 2, 1, 3]);
}

#[test]
fn physical_offsets_and_7x_ring_batches_match_source() {
    let (mut coordinates, cores) = grid_coordinates([2, 2, 2], 1);
    for coordinate in &mut coordinates {
        coordinate[0] -= 3_u8;
        coordinate[1] -= 2_u8;
        coordinate[2] -= 7_u8;
    }
    let devices = PhysicalDevices::new("TPU7x", coordinates, cores);
    let mesh = _7x_create_device_mesh(&[8_usize], &devices)
        .unwrap()
        .unwrap();
    assert_eq!(ids(&mesh), vec![0, 1, 2, 3, 6, 7, 4, 5]);
    assert!(devices.log.borrow().iter().any(|event| event == "as_grid"));

    let (coordinates, cores) = grid_coordinates([2, 2, 4], 1);
    let devices = PhysicalDevices::new("TPU7", coordinates, cores);
    let mesh = _7x_create_device_mesh(&[16_usize], &devices)
        .unwrap()
        .unwrap();
    assert_eq!(
        ids(&mesh),
        vec![0, 1, 2, 3, 6, 7, 4, 5, 8, 9, 10, 11, 14, 15, 12, 13]
    );
}

#[test]
fn physical_errors_preserve_order_and_hole_comparisons() {
    let (mut coordinates, cores) = grid_coordinates([2, 2, 2], 1);
    coordinates[7] = coordinates[6].clone();
    let hole = PhysicalDevices::new("TPU v4", coordinates, cores);
    let error = _get_physical_tpu_mesh(&hole).unwrap_err();
    assert_eq!(error.class, SourceErrorClass::AssertionError);
    assert!(
        error
            .message
            .contains("Constructed mesh contains a \"hole\"")
    );

    let (mut coordinates, cores) = grid_coordinates([2, 2, 2], 1);
    coordinates[7] = coordinates[6].clone();
    let compare_error = PhysicalDevices::new("TPU v4", coordinates, cores).with_compare_error(7);
    let error = _get_physical_tpu_mesh(&compare_error).unwrap_err();
    assert_eq!(error.class, SourceErrorClass::ProviderError);
    assert!(error.message.contains("comparison failure at 7"));
    let log = compare_error.log.borrow();
    assert!(log.iter().any(|event| event == "compare:7"));

    let (coordinates, cores) = grid_coordinates([2, 2, 2], 1);
    let mut mismatch = PhysicalDevices::new("TPU v4", coordinates, cores);
    mismatch.devices.pop();
    let error = _get_physical_tpu_mesh(&mismatch).unwrap_err();
    assert_eq!(error.class, SourceErrorClass::AssertionError);
    assert!(error.message.contains("cores_per_chip"));

    let (coordinates, cores) = grid_coordinates([2, 2, 2], 1);
    let bad_v2 = PhysicalDevices::new("TPU v2", coordinates, cores);
    let error = _get_physical_tpu_mesh(&bad_v2).unwrap_err();
    assert_eq!(error.class, SourceErrorClass::AssertionError);
}

#[test]
fn seven_x_fallbacks_happen_before_physical_metadata_and_reshape_is_last() {
    let (coordinates, cores) = grid_coordinates([1, 1, 1], 1);
    let devices = PhysicalDevices::new("TPU7x", coordinates, cores);
    assert!(
        _7x_create_device_mesh(&[1_usize], &devices)
            .unwrap()
            .is_none()
    );
    assert_eq!(devices.log.borrow().as_slice(), &["len"]);

    let (coordinates, cores) = grid_coordinates([4, 2, 1], 1);
    let devices = PhysicalDevices::new("TPU7x", coordinates, cores);
    assert!(
        _7x_create_device_mesh(&[8_usize], &devices)
            .unwrap()
            .is_none()
    );

    let (coordinates, cores) = grid_coordinates([2, 2, 2], 1);
    let devices = PhysicalDevices::new("TPU7x", coordinates, cores);
    let error = _7x_create_device_mesh(&[7_usize], &devices).unwrap_err();
    assert_eq!(error.class, SourceErrorClass::ValueError);
    let log = devices.log.borrow();
    assert!(log.iter().position(|event| event == "as_grid").is_some());
}

#[test]
fn direct_and_macro_forms_evaluate_inputs_once() {
    let direct_shape_calls = Cell::new(0_u8);
    let direct_device_calls = Cell::new(0_u8);
    let (coordinates, cores) = grid_coordinates([2, 2, 2], 1);
    let direct_devices = PhysicalDevices::new("TPU7x", coordinates, cores);
    let direct = _7x_create_device_mesh(
        {
            direct_shape_calls.set(direct_shape_calls.get() + 1);
            &[8_usize]
        },
        {
            direct_device_calls.set(direct_device_calls.get() + 1);
            &direct_devices
        },
    )
    .unwrap()
    .unwrap();
    assert_eq!(direct_shape_calls.get(), 1);
    assert_eq!(direct_device_calls.get(), 1);

    let (coordinates, cores) = grid_coordinates([2, 2, 2], 1);
    let source_devices = PhysicalDevices::new("TPU7x", coordinates, cores);
    let source = jax::macros::_src::mesh_utils::_7x_create_device_mesh!([8_usize], source_devices,)
        .unwrap()
        .unwrap();
    let (coordinates, cores) = grid_coordinates([2, 2, 2], 1);
    let root_devices = PhysicalDevices::new("TPU7x", coordinates, cores);
    let root = jax::_7x_create_device_mesh!([8_usize], root_devices)
        .unwrap()
        .unwrap();
    assert_eq!(ids(&direct), ids(&source));
    assert_eq!(ids(&source), ids(&root));

    let (coordinates, cores) = grid_coordinates([2, 2, 2], 1);
    let physical_devices = PhysicalDevices::new("TPU7x", coordinates, cores);
    let direct_physical = _get_physical_tpu_mesh(&physical_devices).unwrap();
    let (coordinates, cores) = grid_coordinates([2, 2, 2], 1);
    let source_physical_devices = PhysicalDevices::new("TPU7x", coordinates, cores);
    let source_physical =
        jax::macros::_src::mesh_utils::_get_physical_tpu_mesh!(source_physical_devices).unwrap();
    let (coordinates, cores) = grid_coordinates([2, 2, 2], 1);
    let root_physical_devices = PhysicalDevices::new("TPU7x", coordinates, cores);
    let root_physical = jax::_get_physical_tpu_mesh!(root_physical_devices).unwrap();
    assert_eq!(ids(&direct_physical), ids(&source_physical));
    assert_eq!(ids(&source_physical), ids(&root_physical));
}

#[test]
fn physical_kind_and_core_error_diagnostics_are_source_shaped() {
    let (coordinates, mut cores) = grid_coordinates([1, 1, 1], 1);
    cores[0] = BigInt::from(1_u8);
    let devices = PhysicalDevices::new("TPU v4", coordinates, cores);
    let error = _get_physical_tpu_mesh(&devices).unwrap_err();
    assert_eq!(error.class, SourceErrorClass::AssertionError);
    assert!(error.message.contains("Got device id 1"));
    assert!(error.message.contains("TPU v4"));
}

#[test]
fn population_product_keeps_bigint_fallback_and_scalar_overflow_boundary() {
    let huge = BigInt::from(1_u8) << 100;
    let coordinates = vec![
        vec![BigInt::from(0_u8), BigInt::from(0_u8), BigInt::from(0_u8)],
        vec![huge, BigInt::from(0_u8), BigInt::from(0_u8)],
    ];
    let devices = PhysicalDevices::new(
        "TPU v4",
        coordinates,
        vec![BigInt::from(0_u8), BigInt::from(0_u8)],
    );
    let error = _get_physical_tpu_mesh(&devices).unwrap_err();
    assert_eq!(error.class, SourceErrorClass::AssertionError);
    assert!(error.message.contains("cores_per_chip"));

    let (coordinates, mut cores) = grid_coordinates([2, 1, 1], 1);
    cores[1] = BigInt::from(1_u8) << 100;
    let devices = PhysicalDevices::new("TPU v4", coordinates, cores);
    let error = _get_physical_tpu_mesh(&devices).unwrap_err();
    assert_eq!(error.class, SourceErrorClass::OverflowError);
}

#[test]
fn population_infers_unsigned_before_modular_product_and_shape_uses_intp() {
    let dimensions = [
        BigInt::from(9_223_372_036_854_775_809_u128),
        BigInt::from(9_223_372_036_854_775_811_u128),
        BigInt::from(12_297_829_382_473_034_411_u128),
    ];
    let coordinates = vec![
        vec![BigInt::from(0_u8), BigInt::from(0_u8), BigInt::from(0_u8)],
        dimensions
            .iter()
            .map(|dimension| dimension - 1_u8)
            .collect(),
    ];
    let devices = PhysicalDevices::new(
        "TPU v4",
        coordinates,
        vec![BigInt::from(0_u8), BigInt::from(1_u8)],
    );
    let error = _get_physical_tpu_mesh(&devices).unwrap_err();
    assert_eq!(error.class, SourceErrorClass::ValueError);
    assert_eq!(error.message, "Maximum allowed dimension exceeded");
}

#[test]
fn placement_getters_are_deferred_and_negative_indices_follow_ndarray_rules() {
    let coordinates = vec![
        vec![BigInt::from(0_u8), BigInt::from(0_u8), BigInt::from(0_u8)],
        vec![BigInt::from(1_u8), BigInt::from(0_u8), BigInt::from(0_u8)],
    ];
    let placement_coordinates = vec![
        vec![BigInt::from(-1_i8), BigInt::from(0_u8), BigInt::from(0_u8)],
        coordinates[0].clone(),
    ];
    let devices = PhysicalDevices::new("TPU v4", coordinates, vec![0_u8.into(), 0_u8.into()])
        .with_placement_coordinates(placement_coordinates);
    let mesh = _get_physical_tpu_mesh(&devices).unwrap();
    assert_eq!(ids(&mesh), vec![1, 0]);

    let coordinates = vec![
        vec![BigInt::from(0_u8), BigInt::from(0_u8), BigInt::from(0_u8)],
        vec![BigInt::from(1_u8), BigInt::from(0_u8), BigInt::from(0_u8)],
    ];
    let devices = PhysicalDevices::new("TPU v2", coordinates, vec![0_u8.into(), 0_u8.into()])
        .with_placement_core_error(0);
    let error = _get_physical_tpu_mesh(&devices).unwrap_err();
    assert_eq!(error.class, SourceErrorClass::ProviderError);
    assert!(error.message.contains("placement core failure at 0"));
    let log = devices.log.borrow();
    let coords = log
        .iter()
        .position(|event| event == "coords_for:0")
        .unwrap();
    let core = log.iter().position(|event| event == "core_for:0").unwrap();
    assert!(coords < core);
}
