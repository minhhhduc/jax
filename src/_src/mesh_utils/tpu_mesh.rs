use super::*;

type NumpyDefaultInt = i64;
#[cfg(target_pointer_width = "32")]
type NumpyDefaultInt = i32;

pub(super) enum PhysicalPopulation {
    Signed(NumpyDefaultInt),
    Unsigned(u64),
    Float(f64),
    Object(BigInt),
}

const PY_LONG_DEFAULT_MAX_STR_DIGITS: u32 = 4300;
const PY_LONG_STR_DIGITS_ERROR: &str = "Exceeds the limit (4300 digits) for integer string conversion; use sys.set_int_max_str_digits() to increase the limit";

fn py_long_decimal_limit() -> &'static BigInt {
    static LIMIT: OnceLock<BigInt> = OnceLock::new();
    LIMIT.get_or_init(|| BigInt::from(10_u8).pow(PY_LONG_DEFAULT_MAX_STR_DIGITS))
}

fn source_decimal_string(value: &BigInt) -> Result<String, SourceError> {
    if value.magnitude() >= py_long_decimal_limit().magnitude() {
        return Err(source_value_error(PY_LONG_STR_DIGITS_ERROR));
    }
    Ok(value.to_string())
}

pub(super) fn source_physical_tuple(values: &[BigInt]) -> Result<String, SourceError> {
    let body = values
        .iter()
        .map(source_decimal_string)
        .collect::<Result<Vec<_>, _>>()?
        .join(", ");
    if values.len() == 1 {
        Ok(format!("({body},)"))
    } else {
        Ok(format!("({body})"))
    }
}

pub(super) fn source_list(values: &[BigInt]) -> Result<String, SourceError> {
    let body = values
        .iter()
        .map(source_decimal_string)
        .collect::<Result<Vec<_>, _>>()?
        .join(", ");
    Ok(format!("[{body}]"))
}

pub(super) fn physical_tuple(values: &[BigInt]) -> String {
    let body = values
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    if values.len() == 1 {
        format!("({body},)")
    } else {
        format!("({body})")
    }
}

fn transpose_trick_available_shapes(shapes: &[(&[usize], &[usize])]) -> String {
    let rendered = shapes
        .iter()
        .map(|(shape, _)| {
            let values = shape.iter().copied().map(BigInt::from).collect::<Vec<_>>();
            physical_tuple(&values)
        })
        .collect::<Vec<_>>();
    format!("[{}]", rendered.join(", "))
}

/// Apply the source's contiguous-submesh transpose trick.
pub fn _transpose_trick<S, D>(
    physical_mesh: &DeviceGrid<D>,
    mesh_shape: &S,
) -> Result<DeviceGrid<D>, SourceError>
where
    S: MeshShapeInput + ?Sized,
{
    let mesh_shape = mesh_shape.shape_values()?;
    let topology = physical_mesh.shape();
    let Some((_, available_shapes)) = _TRANSPOSE_TRICKS
        .iter()
        .find(|(known_topology, _)| *known_topology == topology)
    else {
        let topology = topology
            .iter()
            .copied()
            .map(BigInt::from)
            .collect::<Vec<_>>();
        let topology = source_physical_tuple(&topology)?;
        return Err(source_value_error(format!(
            "create_device_mesh cannot create contiguous submeshes for physical mesh topology {}",
            topology
        )));
    };

    let nontrivial_shape = mesh_shape
        .iter()
        .filter(|dimension| **dimension != BigInt::from(1_u8))
        .cloned()
        .collect::<Vec<_>>();
    let Some((_, transpose)) = available_shapes.iter().find(|(known_shape, _)| {
        known_shape.len() == nontrivial_shape.len()
            && known_shape
                .iter()
                .zip(&nontrivial_shape)
                .all(|(known, requested)| BigInt::from(*known) == *requested)
    }) else {
        let topology = topology
            .iter()
            .copied()
            .map(BigInt::from)
            .collect::<Vec<_>>();
        let mesh_shape = source_physical_tuple(&mesh_shape)?;
        let topology = source_physical_tuple(&topology)?;
        return Err(source_value_error(format!(
            "create_device_mesh cannot create contiguous submeshes for mesh_shape {} and physical mesh topology {}. Available mesh_shapes: {}",
            mesh_shape,
            topology,
            transpose_trick_available_shapes(available_shapes)
        )));
    };

    physical_mesh.transpose(transpose)
}

fn physical_device_list(representations: &[String]) -> String {
    format!("[{}]", representations.join(", "))
}

fn physical_extreme<I>(iterator: I, maximum: bool) -> Result<BigInt, SourceError>
where
    I: Iterator<Item = Result<BigInt, SourceError>>,
{
    let mut iterator = iterator;
    let mut result = iterator.next().ok_or_else(|| {
        source_value_error(if maximum {
            "max() arg is an empty sequence"
        } else {
            "min() arg is an empty sequence"
        })
    })??;
    for value in iterator {
        let value = value?;
        if (maximum && value > result) || (!maximum && value < result) {
            result = value;
        }
    }
    Ok(result)
}

pub(super) fn numpy_population_product(
    dims: &[BigInt],
    cores_per_chip: &BigInt,
) -> Result<PhysicalPopulation, SourceError> {
    // Infer the common Python-int representation before reducing. In
    // particular, a later unsigned value must not retroactively reinterpret a
    // prefix already multiplied in signed arithmetic.
    let all_signed = dims
        .iter()
        .all(|value| NumpyDefaultInt::try_from(value).is_ok());
    let all_unsigned = dims
        .iter()
        .all(|value| value.sign() != num_bigint::Sign::Minus && u64::try_from(value).is_ok());
    let any_object = dims
        .iter()
        .any(|value| NumpyDefaultInt::try_from(value).is_err() && u64::try_from(value).is_err());

    if any_object {
        let mut product = dims
            .iter()
            .fold(BigInt::from(1_u8), |product, value| product * value);
        product *= cores_per_chip;
        return Ok(PhysicalPopulation::Object(product));
    }

    if all_signed {
        let mut product = 1_i128;
        for dimension in dims {
            product = product.wrapping_mul(
                NumpyDefaultInt::try_from(dimension).expect("all_signed was checked above") as i128,
            );
        }
        let cores = NumpyDefaultInt::try_from(cores_per_chip).map_err(|_| {
            overflow_error("Python integer too large to convert to NumPy default integer")
        })?;
        return Ok(PhysicalPopulation::Signed(
            (product as NumpyDefaultInt).wrapping_mul(cores),
        ));
    }

    if all_unsigned {
        let mut product = 1_u64;
        for dimension in dims {
            product = product
                .wrapping_mul(u64::try_from(dimension).expect("all_unsigned was checked above"));
        }
        let cores = u64::try_from(cores_per_chip).map_err(|_| {
            overflow_error("Python integer too large to convert to NumPy unsigned integer")
        })?;
        return Ok(PhysicalPopulation::Unsigned(product.wrapping_mul(cores)));
    }

    // A signed/unsigned Python-int mix has no exact fixed-width integer dtype;
    // NumPy resolves this host reduction through float64.
    let mut product = 1.0_f64;
    for dimension in dims {
        product *= dimension.to_string().parse::<f64>().unwrap_or_else(|_| {
            if dimension.sign() == num_bigint::Sign::Minus {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            }
        });
    }
    product *= cores_per_chip
        .to_string()
        .parse::<f64>()
        .unwrap_or_else(|_| {
            if cores_per_chip.sign() == num_bigint::Sign::Minus {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            }
        });
    Ok(PhysicalPopulation::Float(product))
}

fn physical_population_matches(population: &PhysicalPopulation, length: usize) -> bool {
    match population {
        PhysicalPopulation::Signed(value) => BigInt::from(*value) == BigInt::from(length),
        PhysicalPopulation::Unsigned(value) => *value == length as u64,
        PhysicalPopulation::Float(value) => *value == length as f64,
        PhysicalPopulation::Object(value) => *value == BigInt::from(length),
    }
}

fn physical_population_integer(population: &PhysicalPopulation) -> Option<BigInt> {
    match population {
        PhysicalPopulation::Signed(value) => Some(BigInt::from(*value)),
        PhysicalPopulation::Unsigned(value) => Some(BigInt::from(*value)),
        PhysicalPopulation::Object(value) => Some(value.clone()),
        PhysicalPopulation::Float(_) => None,
    }
}

fn physical_population_float(population: &PhysicalPopulation) -> f64 {
    match population {
        PhysicalPopulation::Signed(value) => *value as f64,
        PhysicalPopulation::Unsigned(value) => *value as f64,
        PhysicalPopulation::Float(value) => *value,
        PhysicalPopulation::Object(value) => value.to_string().parse().unwrap_or_else(|_| {
            if value.sign() == num_bigint::Sign::Minus {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            }
        }),
    }
}

pub(super) fn physical_populations_equal(left: &PhysicalPopulation, right: &PhysicalPopulation) -> bool {
    if matches!(left, PhysicalPopulation::Float(_)) || matches!(right, PhysicalPopulation::Float(_))
    {
        physical_population_float(left) == physical_population_float(right)
    } else {
        physical_population_integer(left) == physical_population_integer(right)
    }
}

pub(super) fn physical_population_equals_bigint(population: &PhysicalPopulation, value: &BigInt) -> bool {
    match population {
        PhysicalPopulation::Signed(number) => BigInt::from(*number) == *value,
        PhysicalPopulation::Unsigned(number) => BigInt::from(*number) == *value,
        PhysicalPopulation::Object(number) => number == value,
        PhysicalPopulation::Float(number) => {
            let value = value.to_string().parse::<f64>().unwrap_or_else(|_| {
                if value.sign() == num_bigint::Sign::Minus {
                    f64::NEG_INFINITY
                } else {
                    f64::INFINITY
                }
            });
            *number == value
        }
    }
}

fn physical_host_dimension(value: &BigInt) -> Result<usize, SourceError> {
    if value.sign() == num_bigint::Sign::Minus {
        return Err(source_value_error("negative dimensions are not allowed"));
    }
    let max_intp = BigInt::from(NumpyDefaultInt::MAX);
    if value > &max_intp {
        return Err(source_value_error("Maximum allowed dimension exceeded"));
    }
    usize::try_from(value).map_err(|_| source_value_error("Maximum allowed dimension exceeded"))
}

fn physical_coordinate_index(
    coordinate: &BigInt,
    minimum: &BigInt,
    dimension: usize,
) -> Result<usize, SourceError> {
    let normalized = coordinate - minimum;
    if normalized.sign() == num_bigint::Sign::Minus {
        let distance =
            usize::try_from(-normalized).map_err(|_| index_error("index out of bounds"))?;
        return dimension
            .checked_sub(distance)
            .filter(|&index| index < dimension)
            .ok_or_else(|| index_error("index out of bounds"));
    }
    let index = usize::try_from(normalized).map_err(|_| index_error("index out of bounds"))?;
    if index >= dimension {
        return Err(index_error("index out of bounds"));
    }
    Ok(index)
}

fn physical_place_index(
    shape: &[usize],
    coords: &[BigInt],
    minimums: &[BigInt],
    core: Option<(BigInt, BigInt, usize)>,
) -> Result<Vec<usize>, SourceError> {
    let mut indices = Vec::with_capacity(shape.len());
    let coordinate_axes = shape.len() - usize::from(core.is_some());
    for axis in 0..coordinate_axes {
        let coordinate = coords
            .get(axis)
            .ok_or_else(|| index_error("tuple index out of range"))?;
        indices.push(physical_coordinate_index(
            coordinate,
            &minimums[axis],
            shape[axis],
        )?);
    }
    if let Some((core_value, minimum_core, dimension)) = core {
        indices.push(physical_coordinate_index(
            &core_value,
            &minimum_core,
            dimension,
        )?);
    }
    Ok(indices)
}

/// Rearrange a live sequence of TPU devices into its source physical object
/// grid. Each metadata phase is intentionally reacquired independently.
pub fn _get_physical_tpu_mesh<I, D>(devices: &I) -> Result<DeviceGrid<D>, SourceError>
where
    I: PhysicalDeviceInput<D> + ?Sized,
    D: Clone,
{
    let device_kind = devices.first_device_kind()?;
    let coordinates = devices
        .physical_coordinates()?
        .collect::<Result<Vec<_>, _>>()?;
    let coord_size = coordinates
        .first()
        .ok_or_else(|| index_error("list index out of range"))?
        .len();

    let mut max_coords = Vec::with_capacity(coord_size);
    for axis in 0..coord_size {
        let values = coordinates.iter().map(|coords| {
            coords
                .get(axis)
                .cloned()
                .ok_or_else(|| index_error("tuple index out of range"))
        });
        max_coords.push(physical_extreme(values, true)?);
    }
    let mut min_coords = Vec::with_capacity(coord_size);
    for axis in 0..coord_size {
        let values = coordinates.iter().map(|coords| {
            coords
                .get(axis)
                .cloned()
                .ok_or_else(|| index_error("tuple index out of range"))
        });
        min_coords.push(physical_extreme(values, false)?);
    }
    let dims = max_coords
        .iter()
        .zip(&min_coords)
        .map(|(high, low)| high - low + 1_u8)
        .collect::<Vec<_>>();

    let max_core = physical_extreme(devices.physical_core_on_chip()?, true)?;
    let min_core = physical_extreme(devices.physical_core_on_chip()?, false)?;
    let cores_per_chip = &max_core - &min_core + 1_u8;

    if dims.len() != 3 {
        return Err(assertion_error(physical_tuple(&dims)));
    }
    let device_len = devices.device_len()?;
    let population = numpy_population_product(&dims, &cores_per_chip)?;
    if !physical_population_matches(&population, device_len) {
        let representations = devices.physical_device_representations()?;
        let dims = source_physical_tuple(&dims)?;
        let cores_per_chip = source_decimal_string(&cores_per_chip)?;
        return Err(assertion_error(format!(
            "jax_devices={} dims={} cores_per_chip={}",
            physical_device_list(&representations),
            dims,
            cores_per_chip,
        )));
    }

    let output_shape = if device_kind == _TPU_V2 || device_kind == _TPU_V3 {
        dims[..2]
            .iter()
            .map(physical_host_dimension)
            .collect::<Result<Vec<_>, _>>()?
            .into_iter()
            .chain(std::iter::once(physical_host_dimension(&cores_per_chip)?))
            .collect::<Vec<_>>()
    } else if device_kind == _TPU_7X
        || device_kind == _TPU_7
        || device_kind == _TPU_8I
        || ((device_kind == _TPU_V5P || device_kind == _TPU_V5)
            && cores_per_chip == BigInt::from(2_u8))
    {
        dims.iter()
            .map(physical_host_dimension)
            .collect::<Result<Vec<_>, _>>()?
            .into_iter()
            .chain(std::iter::once(physical_host_dimension(&cores_per_chip)?))
            .collect::<Vec<_>>()
    } else {
        dims.iter()
            .map(physical_host_dimension)
            .collect::<Result<Vec<_>, _>>()?
    };

    let slot_count = output_shape.iter().try_fold(1_usize, |size, &dimension| {
        size.checked_mul(dimension)
            .ok_or_else(|| overflow_error("physical mesh shape exceeds host limits"))
    })?;
    let mut raw_slots = Vec::new();
    raw_slots
        .try_reserve_exact(slot_count)
        .map_err(|_| memory_error("unable to allocate physical mesh object grid"))?;
    raw_slots.resize_with(slot_count, || None::<D>);
    let mut slots = ndarray::ArrayD::from_shape_vec(IxDyn(&output_shape), raw_slots)
        .map_err(|_| source_value_error("physical mesh shape does not match object grid"))?;

    for placement in devices.physical_placements()? {
        let device = placement?;
        let coords = devices.physical_coordinates_for_device(&device)?;
        let core_axis = if device_kind == _TPU_V2 || device_kind == _TPU_V3 {
            let z = coords
                .get(2)
                .ok_or_else(|| index_error("tuple index out of range"))?;
            if *z != BigInt::from(0_u8) {
                let repr = devices.physical_device_repr(&device)?;
                return Err(assertion_error(repr));
            }
            let core = devices.physical_core_on_chip_for_device(&device)?;
            Some((core, min_core.clone(), output_shape[2]))
        } else if device_kind == _TPU_7X
            || device_kind == _TPU_7
            || device_kind == _TPU_8I
            || ((device_kind == _TPU_V5P || device_kind == _TPU_V5)
                && cores_per_chip == BigInt::from(2_u8))
        {
            let core = devices.physical_core_on_chip_for_device(&device)?;
            Some((
                core,
                min_core.clone(),
                *output_shape.last().expect("core axis exists"),
            ))
        } else {
            let core = devices.physical_core_on_chip_for_device(&device)?;
            if core != BigInt::from(0_u8) {
                let diagnostic_core = devices.physical_core_for_device(&device)?;
                let diagnostic_core = source_decimal_string(&diagnostic_core)?;
                let repr = devices.physical_device_repr(&device)?;
                return Err(assertion_error(format!(
                    "Creating meshes for TPU >v3 requires one device per chip (\"megacore\" mode). Got device id {diagnostic_core} for a device of kind {device_kind}: {repr}."
                )));
            }
            None
        };
        let indices = physical_place_index(&output_shape, &coords, &min_coords, core_axis)?;
        slots[IxDyn(&indices)] = Some(device);
    }

    let mut has_hole = false;
    for slot in slots.iter() {
        match slot {
            None => has_hole = true,
            Some(device) => {
                if devices.physical_compare_none(device)? {
                    has_hole = true;
                }
            }
        }
    }
    if has_hole {
        let representations = devices.physical_device_representations()?;
        return Err(assertion_error(format!(
            "Constructed mesh contains a \"hole\"; probable cause: coordinates of jax_devices are not a contiguous cuboid: {}",
            physical_device_list(&representations)
        )));
    }

    let values = slots
        .into_iter()
        .map(|slot| slot.expect("hole check completed"))
        .collect::<Vec<_>>();
    DeviceGrid::from_vec(values, &output_shape)
}

/// Create a device mesh for the source TPU7x/TPU7 small topologies.
pub fn _7x_create_device_mesh<S, I, D>(
    mesh_shape: &S,
    devices: &I,
) -> Result<Option<DeviceGrid<D>>, SourceError>
where
    S: MeshShapeInput + ?Sized,
    I: PhysicalDeviceInput<D> + ?Sized,
    D: Clone,
{
    let device_len = devices.device_len()?;
    if device_len % 8 != 0 || device_len > 32 {
        return Ok(None);
    }

    let physical_mesh = _get_physical_tpu_mesh(devices)?;
    if physical_mesh.shape()[0] > 2 || physical_mesh.shape()[1] > 2 {
        return Ok(None);
    }

    let mut indices = Vec::with_capacity(device_len);
    for offset in (0..device_len).step_by(8) {
        indices.extend(
            _7X_TRAY_2x2x2_RING_ORDER
                .iter()
                .map(|&index| index + offset),
        );
    }
    let device_mesh = devices.as_device_grid()?;
    let device_mesh = device_mesh.gather(&indices)?;
    Ok(Some(device_mesh.reshape(mesh_shape)?))
}

pub fn _tpu_v2_v3_create_device_mesh<S, I, D>(
    mesh_shape: &S,
    devices: &I,
) -> Result<DeviceGrid<D>, SourceError>
where
    S: MeshShapeInput + ?Sized,
    I: DeviceInput<D> + ?Sized,
    D: Clone,
{
    let device_len = devices.device_len()?;
    if device_len == 8 {
        let device_mesh = devices.as_device_grid()?;
        let device_mesh = device_mesh.gather(&_TRAY_RING_ORDER[..])?;
        return device_mesh.reshape(mesh_shape);
    }

    let shape_len = mesh_shape.shape_len()?;
    if shape_len == 0 {
        return Err(SourceError::new(
            SourceErrorClass::IndexError,
            "tuple index out of range",
        ));
    }
    let last = mesh_shape.shape_at(shape_len - 1)?;
    let device_mesh = devices.as_device_grid()?.reshape(mesh_shape)?;
    if last == BigInt::from(8_u8) {
        let rank = device_mesh.shape().len();
        if rank == 0 {
            return Err(SourceError::new(
                SourceErrorClass::IndexError,
                "too many indices for array: array is 0-dimensional, but 1 were indexed",
            ));
        }
        device_mesh.gather_axis(rank - 1, &_TRAY_RING_ORDER[..])
    } else {
        Ok(device_mesh)
    }
}

pub fn _v4i_v8i_create_device_mesh<S, I, D>(
    mesh_shape: &S,
    devices: &I,
) -> Result<Option<DeviceGrid<D>>, SourceError>
where
    S: MeshShapeInput + ?Sized,
    I: DeviceInput<D> + ?Sized,
    D: Clone,
{
    if devices.device_len()? != 4 {
        return Ok(None);
    }
    let device_mesh = devices.as_device_grid()?;
    let device_mesh = device_mesh.gather(&_TRAY_2x2_RING_ORDER[..])?;
    Ok(Some(device_mesh.reshape(mesh_shape)?))
}

/// Coordinate-sorted host mesh handler for TPU v5e, v5 lite, and v6 lite.
pub fn _v5e_create_device_mesh<S, I, D>(
    mesh_shape: &S,
    devices: &I,
) -> Result<Option<DeviceGrid<D>>, SourceError>
where
    S: MeshShapeInput + ?Sized,
    I: DeviceMetadataInput<D> + ?Sized,
    D: Clone,
{
    let (order, bounds) = sorted_metadata_devices(devices)?;
    let bound_x = bounds.x + 1_u8;
    let bound_y = bounds.y + 1_u8;
    let bound_z = bounds.z + 1_u8;

    if bound_x == BigInt::from(2_u8)
        && bound_y == BigInt::from(2_u8)
        && bound_z == BigInt::from(1_u8)
        && devices.device_len()? == 4
    {
        let device_mesh = devices.as_device_grid_in_order(&order)?;
        let device_mesh = device_mesh.gather(&_TRAY_2x2_RING_ORDER[..])?;
        return Ok(Some(device_mesh.reshape(mesh_shape)?));
    }

    if devices.device_len()? == 8 {
        let gather_order = if bound_x == BigInt::from(2_u8)
            && bound_y == BigInt::from(2_u8)
            && bound_z == BigInt::from(2_u8)
        {
            &_V5E_TRAY_IOTA_ORDER[..]
        } else {
            &_V5E_TRAY_RING_ORDER[..]
        };
        let device_mesh = devices.as_device_grid_in_order(&order)?;
        let device_mesh = device_mesh.gather(gather_order)?;
        return Ok(Some(device_mesh.reshape(mesh_shape)?));
    }

    if bound_x == BigInt::from(4_u8)
        && bound_y == BigInt::from(4_u8)
        && bound_z == BigInt::from(1_u8)
        && devices.device_len()? == 16
        && max_mesh_shape(mesh_shape)? == BigInt::from(devices.device_len()?)
    {
        let device_mesh = devices.as_device_grid_in_order(&order)?;
        let device_mesh = device_mesh.gather(&_TRAY_4x4_RING_ORDER[..])?;
        return Ok(Some(device_mesh.reshape(mesh_shape)?));
    }

    Ok(None)
}

/// Coordinate-sorted host mesh handler for TPU v5p and v5.
pub fn _v5p_create_device_mesh<S, I, D>(
    mesh_shape: &S,
    devices: &I,
) -> Result<Option<DeviceGrid<D>>, SourceError>
where
    S: MeshShapeInput + ?Sized,
    I: DeviceMetadataInput<D> + ?Sized,
    D: Clone,
{
    let (order, bounds) = sorted_metadata_devices(devices)?;
    if bounds.x + 1_u8 == BigInt::from(2_u8)
        && bounds.y + 1_u8 == BigInt::from(2_u8)
        && bounds.z + 1_u8 == BigInt::from(2_u8)
        && devices.device_len()? == 8
    {
        let device_mesh = devices.as_device_grid_in_order(&order)?;
        let device_mesh = device_mesh.gather(&_V5P_2x2x2_ORDER[..])?;
        return Ok(Some(device_mesh.reshape(mesh_shape)?));
    }
    Ok(None)
}

/// Source device-kind handler selected before the platform fallback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceKindHandler {
    TpuV2V3,
    V4iV8i,
    V5e,
    V5p,
    Tpu7x,
}

const DEVICE_KIND_HANDLER_DICT: &[(&str, DeviceKindHandler)] = &[
    (_TPU_V2, DeviceKindHandler::TpuV2V3),
    (_TPU_V3, DeviceKindHandler::TpuV2V3),
    (_TPU_V4_LITE, DeviceKindHandler::V4iV8i),
    (_TPU_V5_LITE, DeviceKindHandler::V5e),
    (_TPU_V5E, DeviceKindHandler::V5e),
    (_TPU_V5P, DeviceKindHandler::V5p),
    (_TPU_V5, DeviceKindHandler::V5p),
    (_TPU_V6_LITE, DeviceKindHandler::V5e),
    (_TPU_7X, DeviceKindHandler::Tpu7x),
    (_TPU_7, DeviceKindHandler::Tpu7x),
    (_TPU_8I, DeviceKindHandler::V4iV8i),
];

type ErasedDeviceKindHandler = Arc<dyn Any + Send + Sync>;
type TypedDeviceKindHandler<D> = Arc<
    dyn Fn(
            &[BigInt],
            &dyn CreateDeviceMeshInput<D>,
            bool,
        ) -> Result<Option<DeviceGrid<D>>, SourceError>
        + Send
        + Sync,
>;

struct DeviceKindHandlerEntry {
    builtin: Option<DeviceKindHandler>,
    custom: IndexMap<TypeId, ErasedDeviceKindHandler>,
}

/// Shared mutable source registry for device-kind handlers.
#[derive(Clone)]
pub struct DeviceKindHandlerRegistry {
    entries: Arc<RwLock<IndexMap<String, DeviceKindHandlerEntry>>>,
}

fn default_device_kind_entries() -> IndexMap<String, DeviceKindHandlerEntry> {
    DEVICE_KIND_HANDLER_DICT
        .iter()
        .map(|(name, handler)| {
            (
                (*name).to_owned(),
                DeviceKindHandlerEntry {
                    builtin: Some(*handler),
                    custom: IndexMap::new(),
                },
            )
        })
        .collect()
}

fn global_device_kind_entries() -> &'static Arc<RwLock<IndexMap<String, DeviceKindHandlerEntry>>> {
    static ENTRIES: OnceLock<Arc<RwLock<IndexMap<String, DeviceKindHandlerEntry>>>> =
        OnceLock::new();
    ENTRIES.get_or_init(|| Arc::new(RwLock::new(default_device_kind_entries())))
}

impl DeviceKindHandlerRegistry {
    pub fn len(&self) -> usize {
        self.entries
            .read()
            .expect("device handler registry poisoned")
            .len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn keys(&self) -> Vec<String> {
        self.entries
            .read()
            .expect("device handler registry poisoned")
            .keys()
            .cloned()
            .collect()
    }

    /// Return built-in entries in current ordered registry order.
    pub fn snapshot(&self) -> Vec<(String, DeviceKindHandler)> {
        self.entries
            .read()
            .expect("device handler registry poisoned")
            .iter()
            .filter_map(|(name, entry)| entry.builtin.map(|handler| (name.clone(), handler)))
            .collect()
    }

    /// Insert or replace a built-in-compatible entry while preserving key order.
    pub fn insert_builtin(&self, name: impl Into<String>, handler: DeviceKindHandler) {
        let name = name.into();
        let mut entries = self
            .entries
            .write()
            .expect("device handler registry poisoned");
        let replaced = {
            let entry = entries
                .entry(name)
                .or_insert_with(|| DeviceKindHandlerEntry {
                    builtin: Some(handler),
                    custom: IndexMap::new(),
                });
            entry.builtin = Some(handler);
            std::mem::take(&mut entry.custom)
        };
        drop(entries);
        drop(replaced);
    }

    /// Register a typed callback for one device type.
    ///
    /// The callback receives the canonical shape, original provider, and the
    /// source `contiguous_submeshes` option. Returning `None` deliberately
    /// falls through to the original platform dispatch.
    pub fn register<D, F>(&self, name: impl Into<String>, handler: F) -> bool
    where
        D: Clone + DeviceKindInput + 'static,
        F: Fn(
                &[BigInt],
                &dyn CreateDeviceMeshInput<D>,
                bool,
            ) -> Result<Option<DeviceGrid<D>>, SourceError>
            + Send
            + Sync
            + 'static,
    {
        let name = name.into();
        let typed: TypedDeviceKindHandler<D> = Arc::new(handler);
        let erased: ErasedDeviceKindHandler = Arc::new(typed);
        let mut entries = self
            .entries
            .write()
            .expect("device handler registry poisoned");
        let entry = entries
            .entry(name)
            .or_insert_with(|| DeviceKindHandlerEntry {
                builtin: None,
                custom: IndexMap::new(),
            });
        let replaced = entry.custom.shift_remove(&TypeId::of::<D>());
        entry.custom.insert(TypeId::of::<D>(), erased);
        drop(entries);
        let existed = replaced.is_some();
        drop(replaced);
        existed
    }

    pub fn remove(&self, name: &str) -> bool {
        let removed = self
            .entries
            .write()
            .expect("device handler registry poisoned")
            .shift_remove(name);
        let existed = removed.is_some();
        drop(removed);
        existed
    }

    pub fn clear(&self) {
        let old = {
            let mut entries = self
                .entries
                .write()
                .expect("device handler registry poisoned");
            std::mem::take(&mut *entries)
        };
        drop(old);
    }

    pub fn restore_defaults(&self) {
        let old = {
            let mut entries = self
                .entries
                .write()
                .expect("device handler registry poisoned");
            std::mem::replace(&mut *entries, default_device_kind_entries())
        };
        drop(old);
    }

    fn lookup<D>(
        &self,
        name: &str,
    ) -> (Option<DeviceKindHandler>, Option<TypedDeviceKindHandler<D>>)
    where
        D: Clone + DeviceKindInput + 'static,
    {
        let entries = self
            .entries
            .read()
            .expect("device handler registry poisoned");
        entries.get(name).map_or((None, None), |entry| {
            let custom = entry
                .custom
                .get(&TypeId::of::<D>())
                .and_then(|handler| handler.clone().downcast::<TypedDeviceKindHandler<D>>().ok())
                .map(|handler| (*handler).clone());
            (entry.builtin, custom)
        })
    }
}

/// Return the globally shared mutable registry; repeated access aliases it.
pub fn device_kind_handler_dict() -> DeviceKindHandlerRegistry {
    DeviceKindHandlerRegistry {
        entries: Arc::clone(global_device_kind_entries()),
    }
}

pub(super) fn bigint_product(values: &[BigInt]) -> BigInt {
    values
        .iter()
        .fold(BigInt::from(1_u8), |product, value| product * value)
}

pub(super) struct HandlerDispatch<D> {
    pub(super) custom: Option<Option<DeviceGrid<D>>>,
    pub(super) builtin: Option<DeviceKindHandler>,
}

pub(super) fn registry_dispatch<I, D>(
    registry: &DeviceKindHandlerRegistry,
    kind: Option<&str>,
    shape: &[BigInt],
    provider: &I,
    contiguous: bool,
) -> Result<HandlerDispatch<D>, SourceError>
where
    I: CreateDeviceMeshInput<D>,
    D: Clone + DeviceKindInput + 'static,
{
    let Some(kind) = kind else {
        return Ok(HandlerDispatch {
            custom: None,
            builtin: None,
        });
    };
    let (builtin, custom) = registry.lookup::<D>(kind);
    if let Some(custom) = custom {
        return Ok(HandlerDispatch {
            custom: Some(custom(
                shape,
                provider as &dyn CreateDeviceMeshInput<D>,
                contiguous,
            )?),
            builtin,
        });
    }
    Ok(HandlerDispatch {
        custom: None,
        builtin,
    })
}
