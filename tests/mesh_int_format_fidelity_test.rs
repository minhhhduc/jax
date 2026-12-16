use std::cell::RefCell;
use std::rc::Rc;

use jax::_src::core::{SourceError, SourceErrorClass};
use jax::_src::mesh_utils::{
    _get_physical_tpu_mesh, _transpose_trick, DeviceGrid, DeviceInput, PhysicalCoordsIter,
    PhysicalCoreIter, PhysicalDeviceInput, PhysicalPlacementIter,
};
use num_bigint::BigInt;

fn power_of_ten(decimal_exponent: u32) -> BigInt {
    BigInt::from(10_u8).pow(decimal_exponent)
}

#[test]
fn transpose_trick_matches_cpython_integer_string_limit() {
    let physical = DeviceGrid::from_vec(vec![0_usize, 1, 2, 3], &[2, 2, 1]).unwrap();
    let too_large = [power_of_ten(4300)];
    let error = _transpose_trick(&physical, &too_large).unwrap_err();
    assert_eq!(error.class, SourceErrorClass::ValueError);
    assert_eq!(
        error.message,
        "Exceeds the limit (4300 digits) for integer string conversion; use sys.set_int_max_str_digits() to increase the limit"
    );

    let at_limit = [power_of_ten(4299)];
    let error = _transpose_trick(&physical, &at_limit).unwrap_err();
    assert_eq!(error.class, SourceErrorClass::ValueError);
    assert!(!error.message.starts_with("Exceeds the limit"));
    assert!(
        error
            .message
            .starts_with("create_device_mesh cannot create contiguous submeshes for mesh_shape (")
    );
}

struct HugeDevices {
    coordinates: Vec<Vec<BigInt>>,
    cores: Vec<BigInt>,
    diagnostic_cores: Option<BigInt>,
    log: Rc<RefCell<Vec<&'static str>>>,
}

impl HugeDevices {
    fn new(coordinates: Vec<Vec<BigInt>>, cores: Vec<BigInt>) -> Self {
        Self {
            coordinates,
            cores,
            diagnostic_cores: None,
            log: Rc::new(RefCell::new(Vec::new())),
        }
    }

    fn with_diagnostic_cores(mut self, value: BigInt) -> Self {
        self.diagnostic_cores = Some(value);
        self
    }
}

impl DeviceInput<usize> for HugeDevices {
    fn device_len(&self) -> Result<usize, SourceError> {
        self.log.borrow_mut().push("len");
        Ok(self.coordinates.len())
    }

    fn as_device_grid(&self) -> Result<DeviceGrid<usize>, SourceError> {
        DeviceGrid::from_vec(
            (0..self.coordinates.len()).collect(),
            &[self.coordinates.len()],
        )
    }
}

impl PhysicalDeviceInput<usize> for HugeDevices {
    fn first_device_kind(&self) -> Result<String, SourceError> {
        self.log.borrow_mut().push("kind");
        Ok("TPU v4".to_owned())
    }

    fn physical_coordinates(&self) -> Result<PhysicalCoordsIter<'_>, SourceError> {
        self.log.borrow_mut().push("coords");
        Ok(Box::new(self.coordinates.clone().into_iter().map(Ok)))
    }

    fn physical_core_on_chip(&self) -> Result<PhysicalCoreIter<'_>, SourceError> {
        self.log.borrow_mut().push("cores");
        Ok(Box::new(self.cores.clone().into_iter().map(Ok)))
    }

    fn physical_placements(&self) -> Result<PhysicalPlacementIter<'_, usize>, SourceError> {
        self.log.borrow_mut().push("placement");
        Ok(Box::new((0..self.coordinates.len()).map(Ok)))
    }

    fn physical_coordinates_for_device(&self, device: &usize) -> Result<Vec<BigInt>, SourceError> {
        Ok(self.coordinates[*device].clone())
    }

    fn physical_core_on_chip_for_device(&self, device: &usize) -> Result<BigInt, SourceError> {
        Ok(self.cores[*device].clone())
    }

    fn physical_core_for_device(&self, device: &usize) -> Result<BigInt, SourceError> {
        self.log.borrow_mut().push("diagnostic_core");
        Ok(self
            .diagnostic_cores
            .clone()
            .unwrap_or_else(|| self.cores[*device].clone()))
    }

    fn physical_device_repr(&self, _device: &usize) -> Result<String, SourceError> {
        self.log.borrow_mut().push("device_repr");
        Ok("<device>".to_owned())
    }

    fn physical_device_representations(&self) -> Result<Vec<String>, SourceError> {
        self.log.borrow_mut().push("devices_repr");
        Ok(vec!["<device>".to_owned(); self.coordinates.len()])
    }
}

#[test]
fn physical_population_fstring_checks_integer_limit_after_repr_provider() {
    let huge_coordinate = power_of_ten(4300);
    let devices = HugeDevices::new(
        vec![
            vec![BigInt::from(0_u8), BigInt::from(0_u8), BigInt::from(0_u8)],
            vec![
                &huge_coordinate + 1_u8,
                BigInt::from(0_u8),
                BigInt::from(0_u8),
            ],
        ],
        vec![BigInt::from(0_u8), BigInt::from(0_u8)],
    );
    let log = Rc::clone(&devices.log);
    let error = _get_physical_tpu_mesh(&devices).unwrap_err();
    assert_eq!(error.class, SourceErrorClass::ValueError);
    assert_eq!(
        error.message,
        "Exceeds the limit (4300 digits) for integer string conversion; use sys.set_int_max_str_digits() to increase the limit"
    );
    assert_eq!(log.borrow().last().copied(), Some("devices_repr"));
}

#[test]
fn physical_core_fstring_checks_integer_limit_before_device_repr() {
    let huge_core = power_of_ten(4300);
    let devices = HugeDevices::new(
        vec![
            vec![BigInt::from(0_u8), BigInt::from(0_u8), BigInt::from(0_u8)],
            vec![BigInt::from(0_u8), BigInt::from(0_u8), BigInt::from(0_u8)],
        ],
        vec![BigInt::from(0_u8), BigInt::from(1_u8)],
    )
    .with_diagnostic_cores(huge_core);
    let log = Rc::clone(&devices.log);
    let error = _get_physical_tpu_mesh(&devices).unwrap_err();
    assert_eq!(error.class, SourceErrorClass::ValueError);
    assert_eq!(
        error.message,
        "Exceeds the limit (4300 digits) for integer string conversion; use sys.set_int_max_str_digits() to increase the limit"
    );
    assert!(log.borrow().contains(&"diagnostic_core"));
    assert!(!log.borrow().contains(&"device_repr"));
}
