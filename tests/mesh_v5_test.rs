use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::Arc;

use jax::_src::core::{SourceError, SourceErrorClass};
use jax::_src::mesh_utils::{
    _TRAY_2x2_RING_ORDER, _TRAY_4x4_RING_ORDER, _V5E_TRAY_IOTA_ORDER, _V5E_TRAY_RING_ORDER,
    _V5P_2x2x2_ORDER, _v5e_create_device_mesh, _v5p_create_device_mesh, DeviceCoordsIter,
    DeviceGrid, DeviceMetadataInput, MeshShapeInput,
};
use num_bigint::BigInt;

struct MetadataDevices {
    values: Vec<i32>,
    coordinates: Vec<Option<Vec<BigInt>>>,
    log: Rc<RefCell<Vec<String>>>,
    coordinate_error: Option<(usize, usize)>,
    coordinate_pass: Cell<usize>,
}

impl MetadataDevices {
    fn new(values: Vec<i32>, coordinates: Vec<Option<Vec<BigInt>>>) -> Self {
        Self {
            values,
            coordinates,
            log: Rc::new(RefCell::new(Vec::new())),
            coordinate_error: None,
            coordinate_pass: Cell::new(0),
        }
    }

    fn with_coordinate_error(mut self, pass: usize, index: usize) -> Self {
        self.coordinate_error = Some((pass, index));
        self
    }

    fn with_log(mut self, log: Rc<RefCell<Vec<String>>>) -> Self {
        self.log = log;
        self
    }
}

impl DeviceMetadataInput<i32> for MetadataDevices {
    fn coordinates(&self) -> Result<DeviceCoordsIter<'_>, SourceError> {
        let pass = self.coordinate_pass.get();
        self.coordinate_pass.set(pass + 1);
        self.log.borrow_mut().push(format!("coordinates:{pass}"));
        let coordinates = self.coordinates.clone();
        let log = self.log.clone();
        let coordinate_error = self.coordinate_error;
        Ok(Box::new(coordinates.into_iter().enumerate().map(
            move |(index, coordinate)| {
                log.borrow_mut().push(format!("coordinate:{pass}:{index}"));
                if coordinate_error == Some((pass, index)) {
                    return Err(SourceError::new(
                        SourceErrorClass::ProviderError,
                        format!("coordinate failure at pass {pass}, index {index}"),
                    ));
                }
                Ok(coordinate)
            },
        )))
    }

    fn capture_devices(&self) -> Result<Vec<i32>, SourceError> {
        self.log.borrow_mut().push("capture".to_owned());
        Ok(self.values.clone())
    }

    fn coordinates_for_devices<'a>(
        &'a self,
        _devices: &'a [i32],
    ) -> Result<DeviceCoordsIter<'a>, SourceError> {
        let pass = self.coordinate_pass.get();
        self.coordinate_pass.set(pass + 1);
        self.log.borrow_mut().push(format!("coordinates:{pass}"));
        let coordinates = self.coordinates.clone();
        let log = self.log.clone();
        let coordinate_error = self.coordinate_error;
        Ok(Box::new(coordinates.into_iter().enumerate().map(
            move |(index, coordinate)| {
                log.borrow_mut().push(format!("coordinate:{pass}:{index}"));
                if coordinate_error == Some((pass, index)) {
                    return Err(SourceError::new(
                        SourceErrorClass::ProviderError,
                        format!("coordinate failure at pass {pass}, index {index}"),
                    ));
                }
                Ok(coordinate)
            },
        )))
    }

    fn device_len(&self) -> Result<usize, SourceError> {
        self.log.borrow_mut().push("len".to_owned());
        Ok(self.values.len())
    }

    fn as_device_grid_in_order(&self, devices: &[i32]) -> Result<DeviceGrid<i32>, SourceError> {
        self.log.borrow_mut().push(format!("convert:{devices:?}"));
        let values = devices.to_vec();
        DeviceGrid::from_vec(values, &[devices.len()])
    }
}

#[derive(Debug)]
struct IdentityDevice(usize);

struct IdentityMetadataDevices {
    live: Rc<RefCell<Vec<Arc<IdentityDevice>>>>,
    coordinates: Vec<Option<Vec<BigInt>>>,
    coordinate_pass: Cell<usize>,
    mutate_on_key: bool,
    mutate_on_len: bool,
}

impl IdentityMetadataDevices {
    fn new(devices: Vec<Arc<IdentityDevice>>, coordinates: Vec<Option<Vec<BigInt>>>) -> Self {
        Self {
            live: Rc::new(RefCell::new(devices)),
            coordinates,
            coordinate_pass: Cell::new(0),
            mutate_on_key: false,
            mutate_on_len: false,
        }
    }

    fn mutate_on_key(mut self) -> Self {
        self.mutate_on_key = true;
        self
    }

    fn mutate_on_len(mut self) -> Self {
        self.mutate_on_len = true;
        self
    }
}

impl DeviceMetadataInput<Arc<IdentityDevice>> for IdentityMetadataDevices {
    fn coordinates(&self) -> Result<DeviceCoordsIter<'_>, SourceError> {
        let coordinates = self.coordinates.clone();
        Ok(Box::new(coordinates.into_iter().map(Ok)))
    }

    fn capture_devices(&self) -> Result<Vec<Arc<IdentityDevice>>, SourceError> {
        Ok(self.live.borrow().clone())
    }

    fn coordinates_for_devices<'a>(
        &'a self,
        _devices: &'a [Arc<IdentityDevice>],
    ) -> Result<DeviceCoordsIter<'a>, SourceError> {
        let pass = self.coordinate_pass.get();
        self.coordinate_pass.set(pass + 1);
        let coordinates = self.coordinates.clone();
        let live = self.live.clone();
        let mutate_on_key = self.mutate_on_key && pass == 0;
        Ok(Box::new(coordinates.into_iter().enumerate().map(
            move |(index, coordinate)| {
                if mutate_on_key && index == 0 {
                    live.borrow_mut()[0] = Arc::new(IdentityDevice(100));
                }
                Ok(coordinate)
            },
        )))
    }

    fn device_len(&self) -> Result<usize, SourceError> {
        if self.mutate_on_len {
            self.live.borrow_mut()[0] = Arc::new(IdentityDevice(200));
        }
        Ok(self.live.borrow().len())
    }

    fn as_device_grid_in_order(
        &self,
        devices: &[Arc<IdentityDevice>],
    ) -> Result<DeviceGrid<Arc<IdentityDevice>>, SourceError> {
        DeviceGrid::from_vec(devices.to_vec(), &[devices.len()])
    }
}

fn coords_for_shape(shape: &[usize]) -> Vec<Option<Vec<BigInt>>> {
    let mut coordinates = Vec::new();
    for z in 0..shape[2] {
        for y in 0..shape[1] {
            for x in 0..shape[0] {
                coordinates.push(Some(vec![
                    BigInt::from(x),
                    BigInt::from(y),
                    BigInt::from(z),
                ]));
            }
        }
    }
    coordinates
}

fn ids_for_input_order(count: usize) -> Vec<i32> {
    (0..count as i32).rev().collect()
}

fn reversed_coords_for_shape(shape: &[usize]) -> Vec<Option<Vec<BigInt>>> {
    let mut coordinates = coords_for_shape(shape);
    coordinates.reverse();
    coordinates
}

fn assert_sorted_mesh(mesh: &DeviceGrid<i32>, expected: &[i32]) {
    assert_eq!(mesh.shape(), &[expected.len()]);
    assert_eq!(mesh.to_vec().unwrap(), expected);
}

struct LoggedShape {
    values: Vec<BigInt>,
    log: Rc<RefCell<Vec<String>>>,
    fail_at: Option<usize>,
}

impl MeshShapeInput for LoggedShape {
    fn shape_len(&self) -> Result<usize, SourceError> {
        self.log.borrow_mut().push("shape_len".to_owned());
        Ok(self.values.len())
    }

    fn shape_at(&self, index: usize) -> Result<BigInt, SourceError> {
        self.log.borrow_mut().push(format!("shape_at:{index}"));
        if self.fail_at == Some(index) {
            return Err(SourceError::new(
                SourceErrorClass::ProviderError,
                format!("shape failure at index {index}"),
            ));
        }
        self.values
            .get(index)
            .cloned()
            .ok_or_else(|| SourceError::new(SourceErrorClass::IndexError, "shape index"))
    }
}

#[test]
fn v5e_constants_and_ring_iota_branches_match_source() {
    assert_eq!(_TRAY_2x2_RING_ORDER, &[0, 1, 3, 2]);
    assert_eq!(
        _TRAY_4x4_RING_ORDER,
        &[0, 1, 2, 3, 7, 6, 5, 9, 10, 11, 15, 14, 13, 12, 8, 4]
    );
    assert_eq!(_V5E_TRAY_RING_ORDER, &[0, 1, 2, 3, 7, 6, 5, 4]);
    assert_eq!(_V5E_TRAY_IOTA_ORDER, &[0, 4, 2, 6, 1, 5, 3, 7]);
    assert_eq!(_V5P_2x2x2_ORDER, &[0, 1, 3, 2, 6, 7, 5, 4]);

    let ring = MetadataDevices::new(
        ids_for_input_order(8),
        reversed_coords_for_shape(&[4, 2, 1]),
    );
    let mesh = _v5e_create_device_mesh(&[8_usize], &ring).unwrap().unwrap();
    assert_sorted_mesh(&mesh, &[0, 1, 2, 3, 7, 6, 5, 4]);

    let iota = MetadataDevices::new(
        ids_for_input_order(8),
        reversed_coords_for_shape(&[2, 2, 2]),
    );
    let mesh = _v5e_create_device_mesh(&[8_usize], &iota).unwrap().unwrap();
    assert_sorted_mesh(&mesh, &[0, 4, 2, 6, 1, 5, 3, 7]);

    let four = MetadataDevices::new(
        ids_for_input_order(4),
        reversed_coords_for_shape(&[2, 2, 1]),
    );
    let mesh = _v5e_create_device_mesh(&[4_usize], &four).unwrap().unwrap();
    assert_sorted_mesh(&mesh, &[0, 1, 3, 2]);
}

#[test]
fn v5e_four_by_four_requires_replica_mesh_shape() {
    let devices = MetadataDevices::new(
        ids_for_input_order(16),
        reversed_coords_for_shape(&[4, 4, 1]),
    );
    let mesh = _v5e_create_device_mesh(&[16_usize], &devices)
        .unwrap()
        .unwrap();
    assert_sorted_mesh(
        &mesh,
        &[0, 1, 2, 3, 7, 6, 5, 9, 10, 11, 15, 14, 13, 12, 8, 4],
    );

    let fallback = MetadataDevices::new(
        ids_for_input_order(16),
        reversed_coords_for_shape(&[4, 4, 1]),
    );
    assert!(
        _v5e_create_device_mesh(&[8_usize, 2], &fallback)
            .unwrap()
            .is_none()
    );
    assert!(
        !fallback
            .log
            .borrow()
            .iter()
            .any(|event| event.starts_with("convert:"))
    );
}

#[test]
fn v5e_four_by_four_preserves_repeated_len_and_mesh_max_order() {
    let shared_log = Rc::new(RefCell::new(Vec::new()));
    let devices = MetadataDevices::new(
        ids_for_input_order(16),
        reversed_coords_for_shape(&[4, 4, 1]),
    )
    .with_log(shared_log.clone());
    let shape = LoggedShape {
        values: vec![BigInt::from(16_u8)],
        log: shared_log.clone(),
        fail_at: None,
    };
    let mesh = _v5e_create_device_mesh(&shape, &devices).unwrap().unwrap();
    assert_sorted_mesh(
        &mesh,
        &[0, 1, 2, 3, 7, 6, 5, 9, 10, 11, 15, 14, 13, 12, 8, 4],
    );

    let events = shared_log.borrow();
    assert_eq!(events.iter().filter(|event| *event == "len").count(), 3);
    let conversion = events
        .iter()
        .position(|event| event.starts_with("convert:"))
        .unwrap();
    let final_len = events[..conversion]
        .iter()
        .rposition(|event| event == "len")
        .unwrap();
    let max_shape = events[..final_len]
        .iter()
        .rposition(|event| event == "shape_len")
        .unwrap();
    assert!(max_shape < final_len);
    assert!(final_len < conversion);
}

#[test]
fn v5e_four_by_four_shape_failure_stops_final_length_and_conversion() {
    let shared_log = Rc::new(RefCell::new(Vec::new()));
    let devices = MetadataDevices::new(
        ids_for_input_order(16),
        reversed_coords_for_shape(&[4, 4, 1]),
    )
    .with_log(shared_log.clone());
    let shape = LoggedShape {
        values: vec![BigInt::from(16_u8)],
        log: shared_log.clone(),
        fail_at: Some(0),
    };
    let error = _v5e_create_device_mesh(&shape, &devices).unwrap_err();
    assert_eq!(error.class, SourceErrorClass::ProviderError);
    assert_eq!(error.message, "shape failure at index 0");

    let events = shared_log.borrow();
    assert_eq!(events.iter().filter(|event| *event == "len").count(), 2);
    assert!(!events.iter().any(|event| event.starts_with("convert:")));
}

#[test]
fn v5p_supported_topology_and_unsupported_fallback_match_source() {
    let devices = MetadataDevices::new(
        ids_for_input_order(8),
        reversed_coords_for_shape(&[2, 2, 2]),
    );
    let mesh = _v5p_create_device_mesh(&[8_usize], &devices)
        .unwrap()
        .unwrap();
    assert_sorted_mesh(&mesh, &[0, 1, 3, 2, 6, 7, 5, 4]);

    let fallback = MetadataDevices::new(
        ids_for_input_order(8),
        reversed_coords_for_shape(&[4, 2, 1]),
    );
    assert!(
        _v5p_create_device_mesh(&[8_usize], &fallback)
            .unwrap()
            .is_none()
    );
    assert!(
        !fallback
            .log
            .borrow()
            .iter()
            .any(|event| event.starts_with("convert:"))
    );
}

#[test]
fn metadata_passes_are_distinct_cached_and_source_ordered() {
    let devices = MetadataDevices::new(
        ids_for_input_order(8),
        reversed_coords_for_shape(&[2, 2, 2]),
    );
    let log = devices.log.clone();
    let mesh = _v5e_create_device_mesh(&[8_usize], &devices)
        .unwrap()
        .unwrap();
    assert_sorted_mesh(&mesh, &[0, 4, 2, 6, 1, 5, 3, 7]);

    let events = log.borrow();
    assert_eq!(events[0], "coordinates:0");
    assert_eq!(events[9], "capture");
    assert_eq!(events[10], "coordinates:1");
    assert_eq!(
        events
            .iter()
            .filter(|event| event.starts_with("coordinates:"))
            .count(),
        2
    );
    assert_eq!(
        events
            .iter()
            .filter(|event| event.starts_with("coordinate:0:"))
            .count(),
        8
    );
    assert_eq!(
        events
            .iter()
            .filter(|event| event.starts_with("coordinate:1:"))
            .count(),
        8
    );
    let len_index = events.iter().position(|event| event == "len").unwrap();
    let convert_index = events
        .iter()
        .position(|event| event.starts_with("convert:"))
        .unwrap();
    assert!(len_index > 16);
    assert!(convert_index > len_index);
}

#[test]
fn second_pass_keeps_captured_identity_and_stable_equal_keys() {
    let original = (0..8)
        .map(|id| Arc::new(IdentityDevice(id)))
        .collect::<Vec<_>>();
    let equal_key_coordinates = vec![
        Some(vec![0_u8.into(), 0_u8.into(), 0_u8.into()]),
        Some(vec![0_u8.into(), 0_u8.into(), 0_u8.into()]),
        Some(vec![1_u8.into(), 0_u8.into(), 0_u8.into()]),
        Some(vec![1_u8.into(), 0_u8.into(), 0_u8.into()]),
        Some(vec![0_u8.into(), 1_u8.into(), 1_u8.into()]),
        Some(vec![0_u8.into(), 1_u8.into(), 1_u8.into()]),
        Some(vec![1_u8.into(), 1_u8.into(), 1_u8.into()]),
        Some(vec![1_u8.into(), 1_u8.into(), 1_u8.into()]),
    ];
    let devices = IdentityMetadataDevices::new(original.clone(), equal_key_coordinates.clone())
        .mutate_on_key();
    let mesh = _v5p_create_device_mesh(&[8_usize], &devices)
        .unwrap()
        .unwrap();
    let sorted = mesh.to_vec().unwrap();
    assert_eq!(
        sorted.iter().map(|device| device.0).collect::<Vec<_>>(),
        vec![0, 1, 3, 2, 6, 7, 5, 4]
    );
    let expected_order = [0_usize, 1, 3, 2, 6, 7, 5, 4];
    assert!(
        sorted
            .iter()
            .zip(expected_order)
            .all(|(actual, expected)| Arc::ptr_eq(actual, &original[expected]))
    );

    let later_len =
        IdentityMetadataDevices::new(original.clone(), equal_key_coordinates).mutate_on_len();
    let mesh = _v5p_create_device_mesh(&[8_usize], &later_len)
        .unwrap()
        .unwrap();
    let sorted = mesh.to_vec().unwrap();
    assert!(
        sorted
            .iter()
            .zip(expected_order)
            .all(|(actual, expected)| Arc::ptr_eq(actual, &original[expected]))
    );
}

#[test]
fn metadata_errors_and_malformed_winner_stop_before_conversion() {
    let first_error = MetadataDevices::new(
        ids_for_input_order(8),
        reversed_coords_for_shape(&[2, 2, 2]),
    )
    .with_coordinate_error(0, 3);
    let error = _v5e_create_device_mesh(&[8_usize], &first_error).unwrap_err();
    assert_eq!(error.class, SourceErrorClass::ProviderError);
    assert!(error.message.contains("pass 0, index 3"));
    assert_eq!(
        first_error
            .log
            .borrow()
            .iter()
            .filter(|event| event.starts_with("coordinates:"))
            .count(),
        1
    );
    assert!(!first_error.log.borrow().iter().any(|event| event == "len"));

    let second_error = MetadataDevices::new(
        ids_for_input_order(8),
        reversed_coords_for_shape(&[2, 2, 2]),
    )
    .with_coordinate_error(1, 4);
    let error = _v5e_create_device_mesh(&[8_usize], &second_error).unwrap_err();
    assert_eq!(error.class, SourceErrorClass::ProviderError);
    assert!(error.message.contains("pass 1, index 4"));
    assert!(!second_error.log.borrow().iter().any(|event| event == "len"));

    let mut malformed = vec![Some(vec![BigInt::from(0_u8); 3]); 8];
    malformed[0] = Some(vec![BigInt::from(0_u8), BigInt::from(1_u8)]);
    let error = _v5p_create_device_mesh(
        &[8_usize],
        &MetadataDevices::new(ids_for_input_order(8), malformed),
    )
    .unwrap_err();
    assert_eq!(error.class, SourceErrorClass::ValueError);
    assert_eq!(
        error.message,
        "not enough values to unpack (expected 3, got 2)"
    );
}

#[test]
fn missing_coordinates_use_source_default_and_nonwinner_malformed_values_sort() {
    let missing = MetadataDevices::new(ids_for_input_order(8), vec![None; 8]);
    assert!(
        _v5p_create_device_mesh(&[8_usize], &missing)
            .unwrap()
            .is_none()
    );

    let mut coordinates = reversed_coords_for_shape(&[2, 2, 2]);
    coordinates[7] = Some(vec![BigInt::from(0_u8), BigInt::from(0_u8)]);
    let devices = MetadataDevices::new(ids_for_input_order(8), coordinates);
    let mesh = _v5p_create_device_mesh(&[8_usize], &devices)
        .unwrap()
        .unwrap();
    assert_eq!(mesh.shape(), &[8]);
}

#[test]
fn public_function_and_macro_forms_share_core_and_evaluate_once() {
    let function_devices = MetadataDevices::new(
        ids_for_input_order(8),
        reversed_coords_for_shape(&[2, 2, 2]),
    );
    let function_mesh = _v5p_create_device_mesh(&[8_usize], &function_devices)
        .unwrap()
        .unwrap();

    let shape_calls = Cell::new(0_u8);
    let device_calls = Cell::new(0_u8);
    let macro_devices = MetadataDevices::new(
        ids_for_input_order(8),
        reversed_coords_for_shape(&[2, 2, 2]),
    );
    let macro_mesh = jax::macros::_src::mesh_utils::_v5p_create_device_mesh!(
        {
            shape_calls.set(shape_calls.get() + 1);
            &[8_usize]
        },
        {
            device_calls.set(device_calls.get() + 1);
            macro_devices
        },
    )
    .unwrap()
    .unwrap();
    assert_eq!(shape_calls.get(), 1);
    assert_eq!(device_calls.get(), 1);
    assert_eq!(
        macro_mesh.to_vec().unwrap(),
        function_mesh.to_vec().unwrap()
    );

    let root_devices = MetadataDevices::new(
        ids_for_input_order(8),
        reversed_coords_for_shape(&[2, 2, 2]),
    );
    let root_mesh = jax::_v5p_create_device_mesh!([8_usize], root_devices)
        .unwrap()
        .unwrap();
    assert_eq!(root_mesh.to_vec().unwrap(), function_mesh.to_vec().unwrap());

    let direct_v5e_shape_calls = Cell::new(0_u8);
    let direct_v5e_device_calls = Cell::new(0_u8);
    let direct_v5e_devices = MetadataDevices::new(
        ids_for_input_order(8),
        reversed_coords_for_shape(&[2, 2, 2]),
    );
    let direct_v5e_mesh = _v5e_create_device_mesh(
        {
            direct_v5e_shape_calls.set(direct_v5e_shape_calls.get() + 1);
            &[8_usize]
        },
        {
            direct_v5e_device_calls.set(direct_v5e_device_calls.get() + 1);
            &direct_v5e_devices
        },
    )
    .unwrap()
    .unwrap();
    assert_eq!(direct_v5e_shape_calls.get(), 1);
    assert_eq!(direct_v5e_device_calls.get(), 1);

    let source_shape_calls = Cell::new(0_u8);
    let source_device_calls = Cell::new(0_u8);
    let source_devices = MetadataDevices::new(
        ids_for_input_order(8),
        reversed_coords_for_shape(&[2, 2, 2]),
    );
    let source_mesh = jax::macros::_src::mesh_utils::_v5e_create_device_mesh!(
        {
            source_shape_calls.set(source_shape_calls.get() + 1);
            [8_usize]
        },
        {
            source_device_calls.set(source_device_calls.get() + 1);
            source_devices
        },
    )
    .unwrap()
    .unwrap();
    assert_eq!(source_shape_calls.get(), 1);
    assert_eq!(source_device_calls.get(), 1);

    let root_shape_calls = Cell::new(0_u8);
    let root_device_calls = Cell::new(0_u8);
    let root_devices = MetadataDevices::new(
        ids_for_input_order(8),
        reversed_coords_for_shape(&[2, 2, 2]),
    );
    let root_v5e_mesh = jax::_v5e_create_device_mesh!(
        {
            root_shape_calls.set(root_shape_calls.get() + 1);
            [8_usize]
        },
        {
            root_device_calls.set(root_device_calls.get() + 1);
            root_devices
        },
    )
    .unwrap()
    .unwrap();
    assert_eq!(root_shape_calls.get(), 1);
    assert_eq!(root_device_calls.get(), 1);
    assert_eq!(
        direct_v5e_mesh.to_vec().unwrap(),
        source_mesh.to_vec().unwrap()
    );
    assert_eq!(
        source_mesh.to_vec().unwrap(),
        root_v5e_mesh.to_vec().unwrap()
    );
}
