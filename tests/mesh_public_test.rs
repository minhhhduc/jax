use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use jax::_src::core::{SourceError, SourceErrorClass};
use jax::_src::mesh_utils::{
    CreateDeviceMeshInput, DeviceCoordsIter, DeviceGrid, DeviceInput, DeviceKindInput,
    DeviceMetadataInput, MeshShapeInput, PhysicalCoordsIter, PhysicalCoreIter, PhysicalDeviceInput,
    PhysicalPlacementIter,
};
use num_bigint::BigInt;

#[derive(Debug)]
struct Device {
    id: usize,
    kind: Option<String>,
    kind_error: Option<SourceErrorClass>,
    platform: String,
}

impl DeviceKindInput for Device {
    fn device_kind(&self) -> Result<Option<String>, SourceError> {
        if let Some(class) = self.kind_error {
            return Err(SourceError::new(class, "device_kind getter failed"));
        }
        Ok(self.kind.clone())
    }
}

struct Devices {
    values: Vec<Arc<Device>>,
    log: Rc<RefCell<Vec<&'static str>>>,
    platform_reads: Cell<usize>,
    platform_error_on_second: Option<SourceErrorClass>,
}

impl Devices {
    fn new(platform: &str, kind: Option<&str>, ids: &[usize]) -> Self {
        Self {
            values: ids
                .iter()
                .map(|&id| {
                    Arc::new(Device {
                        id,
                        kind: kind.map(str::to_owned),
                        kind_error: None,
                        platform: platform.to_owned(),
                    })
                })
                .collect(),
            log: Rc::new(RefCell::new(Vec::new())),
            platform_reads: Cell::new(0),
            platform_error_on_second: None,
        }
    }

    fn with_platform_error_on_second(mut self, class: SourceErrorClass) -> Self {
        self.platform_error_on_second = Some(class);
        self
    }

    fn physical_coordinates_for(&self, id: usize) -> Vec<BigInt> {
        if self.values.len() == 4 {
            vec![
                BigInt::from(id % 2),
                BigInt::from(id / 2),
                BigInt::from(0_u8),
            ]
        } else if self.values.len() == 16 {
            vec![
                BigInt::from(id % 4),
                BigInt::from((id / 4) % 4),
                BigInt::from(0_u8),
            ]
        } else {
            vec![BigInt::from(0_u8); 3]
        }
    }
}

impl DeviceInput<Arc<Device>> for Devices {
    fn device_len(&self) -> Result<usize, SourceError> {
        self.log.borrow_mut().push("len");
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
                .map(|_| Ok(Some(vec![BigInt::from(0_u8); 3]))),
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
                .map(|_| Ok(Some(vec![BigInt::from(0_u8); 3]))),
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
        Ok(self
            .values
            .first()
            .and_then(|device| device.kind.clone())
            .unwrap_or_default())
    }

    fn physical_coordinates(&self) -> Result<PhysicalCoordsIter<'_>, SourceError> {
        Ok(Box::new(self.values.iter().map(|device| {
            Ok(self.physical_coordinates_for(device.id))
        })))
    }

    fn physical_core_on_chip(&self) -> Result<PhysicalCoreIter<'_>, SourceError> {
        Ok(Box::new(self.values.iter().map(|_| Ok(BigInt::from(0_u8)))))
    }

    fn physical_placements(&self) -> Result<PhysicalPlacementIter<'_, Arc<Device>>, SourceError> {
        Ok(Box::new(self.values.iter().cloned().map(Ok)))
    }

    fn physical_coordinates_for_device(
        &self,
        device: &Arc<Device>,
    ) -> Result<Vec<BigInt>, SourceError> {
        Ok(self.physical_coordinates_for(device.id))
    }

    fn physical_core_on_chip_for_device(
        &self,
        _device: &Arc<Device>,
    ) -> Result<BigInt, SourceError> {
        Ok(BigInt::from(0_u8))
    }

    fn physical_core_for_device(&self, _device: &Arc<Device>) -> Result<BigInt, SourceError> {
        Ok(BigInt::from(0_u8))
    }

    fn physical_device_repr(&self, device: &Arc<Device>) -> Result<String, SourceError> {
        Ok(format!("Device({})", device.id))
    }

    fn physical_device_representations(&self) -> Result<Vec<String>, SourceError> {
        Ok(self
            .values
            .iter()
            .map(|device| format!("Device({})", device.id))
            .collect())
    }
}

impl CreateDeviceMeshInput<Arc<Device>> for Devices {
    fn last_device(&self) -> Result<Arc<Device>, SourceError> {
        self.values.last().cloned().ok_or_else(|| {
            SourceError::new(SourceErrorClass::IndexError, "list index out of range")
        })
    }

    fn device_platform(&self, device: &Arc<Device>) -> Result<String, SourceError> {
        let read = self.platform_reads.get();
        self.platform_reads.set(read + 1);
        self.log.borrow_mut().push("platform");
        if read == 1
            && let Some(class) = self.platform_error_on_second
        {
            return Err(SourceError::new(class, "platform getter failed"));
        }
        Ok(device.platform.clone())
    }

    fn device_id(&self, device: &Arc<Device>) -> Result<BigInt, SourceError> {
        Ok(BigInt::from(device.id))
    }
}

struct InvalidShape;

impl MeshShapeInput for InvalidShape {
    fn shape_len(&self) -> Result<usize, SourceError> {
        Ok(0)
    }

    fn shape_at(&self, _index: usize) -> Result<BigInt, SourceError> {
        unreachable!("invalid shape conversion should short-circuit")
    }

    fn canonical_axis_sizes(&self) -> Result<Option<Vec<BigInt>>, SourceError> {
        Ok(None)
    }

    fn source_repr(&self) -> Result<String, SourceError> {
        Ok("((4,), 4)".to_owned())
    }
}

fn ids(mesh: &DeviceGrid<Arc<Device>>) -> Vec<usize> {
    mesh.to_vec()
        .unwrap()
        .into_iter()
        .map(|device| device.id)
        .collect()
}

static PUBLIC_REGISTRY_TEST_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

struct PublicRegistryTestGuard {
    _lock: MutexGuard<'static, ()>,
    registry: jax::_src::mesh_utils::DeviceKindHandlerRegistry,
}

fn public_registry_test_guard() -> PublicRegistryTestGuard {
    let lock = PUBLIC_REGISTRY_TEST_LOCK.get_or_init(|| Mutex::new(()));
    let lock = match lock.lock() {
        Ok(lock) => lock,
        Err(poisoned) => poisoned.into_inner(),
    };
    let registry = jax::experimental::mesh_utils::device_kind_handler_dict();
    registry.restore_defaults();
    PublicRegistryTestGuard {
        _lock: lock,
        registry,
    }
}

impl Drop for PublicRegistryTestGuard {
    fn drop(&mut self) {
        self.registry.restore_defaults();
    }
}

#[test]
fn public_dispatch_preserves_generic_order_and_bigint_product_gate() {
    let _guard = public_registry_test_guard();
    let devices = Devices::new("cpu", None, &[9, 3]);
    let mesh =
        jax::experimental::mesh_utils::create_device_mesh(&[2_usize], &devices, false, false)
            .unwrap();
    assert_eq!(ids(&mesh), [9, 3]);
    devices.log.borrow_mut().clear();

    let error =
        jax::experimental::mesh_utils::create_device_mesh(&[3_usize], &devices, false, false)
            .unwrap_err();
    assert_eq!(error.class, SourceErrorClass::ValueError);
    assert_eq!(
        error.message,
        "Number of devices 2 must equal the product of mesh_shape (3,)"
    );
    assert_eq!(&*devices.log.borrow(), &["len", "len"]);
}

#[test]
fn pjrt_provider_preserves_empty_device_error_without_fabricating_backend_devices() {
    let devices: Vec<jaxlib::pjrt_client::PjrtDevice> = Vec::new();
    let provider = jax::experimental::mesh_utils::PjrtDeviceMeshInput::new(&devices);
    let error = jax::experimental::mesh_utils::create_device_mesh(
        &[0_usize],
        &provider,
        false,
        false,
    )
    .unwrap_err();
    assert_eq!(error.class, SourceErrorClass::IndexError);
    assert_eq!(error.message, "list index out of range");
}

#[test]
fn public_shape_conversion_precedes_explicit_device_length() {
    let _guard = public_registry_test_guard();
    let devices = Devices::new("cpu", None, &[0]);
    let error =
        jax::experimental::mesh_utils::create_device_mesh(&InvalidShape, &devices, false, false)
            .unwrap_err();
    assert_eq!(error.class, SourceErrorClass::ValueError);
    assert_eq!(
        error.message,
        "`mesh_shape` passed to `create_device_mesh` should be a sequence of ints. Got ((4,), 4)"
    );
    assert!(devices.log.borrow().is_empty());
}

#[test]
fn public_last_device_attribute_errors_propagate() {
    let _guard = public_registry_test_guard();
    let mut devices = Devices::new("cpu", None, &[0]);
    Arc::get_mut(&mut devices.values[0]).unwrap().kind_error =
        Some(SourceErrorClass::AttributeError);
    let error =
        jax::experimental::mesh_utils::create_device_mesh(&[1_usize], &devices, false, false)
            .unwrap_err();
    assert_eq!(error.class, SourceErrorClass::AttributeError);
    assert_eq!(error.message, "device_kind getter failed");
}

#[test]
fn public_platform_fallback_reads_platform_again_and_propagates_second_error() {
    let _guard = public_registry_test_guard();
    let devices = Devices::new("cpu", None, &[0])
        .with_platform_error_on_second(SourceErrorClass::ProviderError);
    let error =
        jax::experimental::mesh_utils::create_device_mesh(&[1_usize], &devices, false, false)
            .unwrap_err();
    assert_eq!(error.class, SourceErrorClass::ProviderError);
    assert_eq!(error.message, "platform getter failed");
    assert_eq!(devices.platform_reads.get(), 2);
}

#[test]
fn public_gpu_dispatch_stably_sorts_ids() {
    let _guard = public_registry_test_guard();
    let devices = Devices::new("gpu", None, &[7, 1, 4]);
    let mesh =
        jax::experimental::mesh_utils::create_device_mesh(&[3_usize], &devices, false, false)
            .unwrap();
    assert_eq!(ids(&mesh), [1, 4, 7]);
}

#[test]
fn public_tpu_handler_precedes_platform_fallback() {
    let _guard = public_registry_test_guard();
    let devices = Devices::new("tpu", Some("TPU v2"), &[0, 1, 2, 3, 4, 5, 6, 7]);
    let mesh =
        jax::experimental::mesh_utils::create_device_mesh(&[8_usize], &devices, false, false)
            .unwrap();
    assert_eq!(ids(&mesh), [0, 1, 2, 3, 6, 7, 4, 5]);
}

#[test]
fn public_tpu_fallback_passes_contiguous_and_split_flags() {
    let _guard = public_registry_test_guard();
    let devices = Devices::new("tpu", Some("TPU v4"), &[0, 1, 2, 3]);
    let mesh =
        jax::experimental::mesh_utils::create_device_mesh(&[2_usize, 2], &devices, true, false)
            .unwrap();
    assert_eq!(mesh.shape(), &[2, 2]);

    let split_devices = Devices::new("tpu", Some("TPU v4"), &(0..16).collect::<Vec<_>>());
    let error = jax::experimental::mesh_utils::create_device_mesh(
        &[2_usize, 2, 4],
        &split_devices,
        false,
        false,
    )
    .unwrap_err();
    assert_eq!(error.class, SourceErrorClass::NotImplementedError);
    let mesh = jax::experimental::mesh_utils::create_device_mesh(
        &[2_usize, 2, 4],
        &split_devices,
        false,
        true,
    )
    .unwrap();
    assert_eq!(mesh.shape(), &[2, 2, 4]);
}

#[test]
fn experimental_registry_and_macro_share_public_dispatch() {
    let _guard = public_registry_test_guard();
    assert_eq!(
        jax::experimental::mesh_utils::device_kind_handler_dict()
            .snapshot()
            .len(),
        11
    );
    let devices = Devices::new("cpu", None, &[2, 1]);
    let mesh = jax::macros::_src::mesh_utils::create_device_mesh!([2_usize], devices,).unwrap();
    assert_eq!(ids(&mesh), [2, 1]);
}

#[test]
fn mutable_handler_registry_aliases_replaces_reenters_and_falls_through() {
    let _guard = public_registry_test_guard();
    let registry = jax::experimental::mesh_utils::device_kind_handler_dict();
    let alias = jax::experimental::mesh_utils::device_kind_handler_dict();
    assert_eq!(registry.snapshot().len(), 11);
    assert_eq!(registry.snapshot().len(), alias.snapshot().len());

    let calls = Arc::new(AtomicUsize::new(0));
    let seen_contiguous = Arc::new(AtomicUsize::new(0));
    let calls_for_handler = Arc::clone(&calls);
    let contiguous_for_handler = Arc::clone(&seen_contiguous);
    assert!(
        !registry.register::<Arc<Device>, _>("custom", move |shape, provider, contiguous| {
            calls_for_handler.fetch_add(1, Ordering::SeqCst);
            if contiguous {
                contiguous_for_handler.fetch_add(1, Ordering::SeqCst);
            }
            provider.as_device_grid()?.reshape(shape).map(Some)
        },)
    );
    assert_eq!(registry.keys().last().map(String::as_str), Some("custom"));
    let devices = Devices::new("cpu", Some("custom"), &[0, 1]);
    let mesh = jax::experimental::mesh_utils::create_device_mesh(&[2_usize], &devices, true, false)
        .unwrap();
    assert_eq!(ids(&mesh), [0, 1]);
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(seen_contiguous.load(Ordering::SeqCst), 1);

    let reentrant = registry.clone();
    assert!(registry.register::<Arc<Device>, _>(
        "custom",
        move |_shape, _provider, _contiguous| {
            reentrant.remove("custom");
            Ok(None)
        },
    ));
    let devices = Devices::new("cpu", Some("custom"), &[4, 5]);
    let mesh =
        jax::experimental::mesh_utils::create_device_mesh(&[2_usize], &devices, false, false)
            .unwrap();
    assert_eq!(ids(&mesh), [4, 5]);
    assert!(!registry.snapshot().iter().any(|(name, _)| name == "custom"));
    assert!(!registry.keys().iter().any(|name| name == "custom"));

    let empty_calls = Arc::new(AtomicUsize::new(0));
    let empty_calls_for_handler = Arc::clone(&empty_calls);
    assert!(
        !registry.register::<Arc<Device>, _>("", move |shape, provider, _contiguous| {
            empty_calls_for_handler.fetch_add(1, Ordering::SeqCst);
            provider.as_device_grid()?.reshape(shape).map(Some)
        },)
    );
    let none_kind = Devices::new("cpu", None, &[4, 5]);
    let mesh =
        jax::experimental::mesh_utils::create_device_mesh(&[2_usize], &none_kind, false, false)
            .unwrap();
    assert_eq!(ids(&mesh), [4, 5]);
    assert_eq!(empty_calls.load(Ordering::SeqCst), 0);
    let empty_kind = Devices::new("cpu", Some(""), &[6, 7]);
    let mesh =
        jax::experimental::mesh_utils::create_device_mesh(&[2_usize], &empty_kind, false, false)
            .unwrap();
    assert_eq!(ids(&mesh), [6, 7]);
    assert_eq!(empty_calls.load(Ordering::SeqCst), 1);
    assert!(registry.remove(""));

    assert!(
        !registry.register::<Arc<Device>, _>("broken", |_shape, _provider, _contiguous| {
            Err(SourceError::new(
                SourceErrorClass::ProviderError,
                "custom handler failed",
            ))
        },)
    );
    let devices = Devices::new("cpu", Some("broken"), &[6, 7]);
    let error =
        jax::experimental::mesh_utils::create_device_mesh(&[2_usize], &devices, false, false)
            .unwrap_err();
    assert_eq!(error.class, SourceErrorClass::ProviderError);
    assert_eq!(error.message, "custom handler failed");
    registry.clear();
    assert!(registry.is_empty());
    let cleared = Devices::new("cpu", Some("broken"), &[6, 7]);
    let mesh =
        jax::experimental::mesh_utils::create_device_mesh(&[2_usize], &cleared, false, false)
            .unwrap();
    assert_eq!(ids(&mesh), [6, 7]);
    registry.restore_defaults();
    assert_eq!(registry.snapshot().len(), 11);
}

#[test]
fn mesh_utils_contract_surface_is_exported() {
    assert_eq!(jax::_src::mesh_utils::_TRAY_RING_ORDER.len(), 8);
    assert_eq!(jax::_src::mesh_utils::_TRAY_RING_ORDER[4], 6);
    assert_eq!(
        jax::experimental::mesh_utils::device_kind_handler_dict()
            .snapshot()
            .len(),
        11
    );
}
