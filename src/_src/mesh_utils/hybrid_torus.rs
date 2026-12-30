use super::*;

/// Creates a performant device mesh from an explicit device provider.
///
/// Device acquisition is provider-owned and occurs before shape conversion,
/// matching the source's `devices = xb.devices()` phase. Use
/// [`create_device_mesh_for_backend`] when the provider is a real PJRT backend.
pub fn create_device_mesh<S, I, D>(
    mesh_shape: &S,
    devices: &I,
    contiguous_submeshes: bool,
    allow_split_physical_axes: bool,
) -> Result<DeviceGrid<D>, SourceError>
where
    S: MeshShapeInput + ?Sized,
    I: CreateDeviceMeshInput<D>,
    D: Clone + DeviceKindInput + 'static,
{
    let new_mesh_shape = match mesh_shape.canonical_axis_sizes()? {
        Some(values) => values,
        None => {
            let source_repr = mesh_shape.source_repr()?;
            return Err(source_value_error(format!(
                "`mesh_shape` passed to `create_device_mesh` should be a sequence of ints. Got {source_repr}"
            )));
        }
    };
    let registry = device_kind_handler_dict();
    create_device_mesh_with_shape(
        &new_mesh_shape,
        devices,
        contiguous_submeshes,
        allow_split_physical_axes,
        move |kind, shape, provider, contiguous| {
            registry_dispatch(&registry, kind, shape, provider, contiguous)
        },
    )
}

/// Create a mesh from devices owned by a real PJRT backend.
///
/// The backend owns device acquisition and lifetime; this adapter only
/// supplies the host-side metadata contract used by `create_device_mesh`.
pub fn create_device_mesh_for_backend<S>(
    mesh_shape: &S,
    backend: &crate::_src::xla_bridge::PjrtBackend,
    contiguous_submeshes: bool,
    allow_split_physical_axes: bool,
) -> Result<DeviceGrid<PjrtDevice>, SourceError>
where
    S: MeshShapeInput + ?Sized,
{
    let devices = backend.devices().map_err(|error| {
        SourceError::with_cause(
            SourceErrorClass::RuntimeError,
            format!("xla_bridge devices failed: {error}"),
            error,
        )
    })?;
    let provider = PjrtDeviceMeshInput::new(&devices);
    create_device_mesh(
        mesh_shape,
        &provider,
        contiguous_submeshes,
        allow_split_physical_axes,
    )
}

fn create_device_mesh_with_shape<I, D, F>(
    new_mesh_shape: &[BigInt],
    devices: &I,
    contiguous_submeshes: bool,
    allow_split_physical_axes: bool,
    dispatch: F,
) -> Result<DeviceGrid<D>, SourceError>
where
    I: CreateDeviceMeshInput<D> + ?Sized,
    D: Clone + DeviceKindInput + 'static,
    F: FnOnce(Option<&str>, &[BigInt], &I, bool) -> Result<HandlerDispatch<D>, SourceError>,
{
    let device_len = DeviceInput::device_len(devices)?;
    if bigint_product(new_mesh_shape) != BigInt::from(device_len) {
        let diagnostic_device_len = DeviceInput::device_len(devices)?;
        let mesh_shape_repr = source_physical_tuple(new_mesh_shape)?;
        return Err(source_value_error(format!(
            "Number of devices {diagnostic_device_len} must equal the product of mesh_shape {mesh_shape_repr}"
        )));
    }

    let last_device = devices.last_device().map_err(|error| {
        if device_len == 0 && error.class == SourceErrorClass::IndexError {
            index_error("list index out of range")
        } else {
            error
        }
    })?;
    let device_kind = last_device.device_kind()?;

    let kind = device_kind.as_deref();
    let dispatch = dispatch(kind, new_mesh_shape, devices, contiguous_submeshes)?;
    let custom_registered = dispatch.custom.is_some();
    if let Some(Some(mesh)) = dispatch.custom {
        return Ok(mesh);
    }
    let builtin = if custom_registered {
        None
    } else {
        dispatch.builtin
    };
    if let Some(handler) = builtin {
        let result = match handler {
            DeviceKindHandler::TpuV2V3 => {
                Some(_tpu_v2_v3_create_device_mesh(&new_mesh_shape, devices)?)
            }
            DeviceKindHandler::V4iV8i => _v4i_v8i_create_device_mesh(&new_mesh_shape, devices)?,
            DeviceKindHandler::V5e => _v5e_create_device_mesh(&new_mesh_shape, devices)?,
            DeviceKindHandler::V5p => _v5p_create_device_mesh(&new_mesh_shape, devices)?,
            DeviceKindHandler::Tpu7x => _7x_create_device_mesh(&new_mesh_shape, devices)?,
        };
        if let Some(result) = result {
            return Ok(result);
        }
    }

    let platform = devices.device_platform(&last_device)?;
    if platform == "tpu" {
        let mut physical_mesh = _get_physical_tpu_mesh(devices)?;
        if contiguous_submeshes {
            physical_mesh = _transpose_trick(&physical_mesh, &new_mesh_shape)?;
        }
        return Ok(_create_device_mesh_for_nd_torus_with_options(
            &physical_mesh,
            &new_mesh_shape,
            allow_split_physical_axes,
        )?
        .0);
    }
    let platform = devices.device_platform(&last_device)?;
    if platform == "gpu" {
        let captured_devices = devices.capture_devices()?;
        let mut keyed_devices = captured_devices
            .into_iter()
            .map(|device| devices.device_id(&device).map(|id| (id, device)))
            .collect::<Result<Vec<_>, _>>()?;
        keyed_devices.sort_by(|left, right| left.0.cmp(&right.0));
        let sorted_devices = keyed_devices
            .into_iter()
            .map(|(_, device)| device)
            .collect::<Vec<_>>();
        return devices
            .as_device_grid_in_order(&sorted_devices)?
            .reshape(&new_mesh_shape);
    }

    DeviceInput::as_device_grid(devices)?.reshape(new_mesh_shape)
}

struct HybridGranuleInput<'a, I: ?Sized, D> {
    source: &'a I,
    devices: &'a [D],
}

impl<'a, I: ?Sized, D> DeviceInput<D> for HybridGranuleInput<'a, I, D>
where
    I: CreateDeviceMeshInput<D>,
    D: Clone + DeviceKindInput + 'static,
{
    fn device_len(&self) -> Result<usize, SourceError> {
        Ok(self.devices.len())
    }

    fn as_device_grid(&self) -> Result<DeviceGrid<D>, SourceError> {
        DeviceGrid::from_vec(self.devices.to_vec(), &[self.devices.len()])
    }
}

impl<'a, I: ?Sized, D> DeviceMetadataInput<D> for HybridGranuleInput<'a, I, D>
where
    I: CreateDeviceMeshInput<D>,
    D: Clone + DeviceKindInput,
{
    fn coordinates(&self) -> Result<DeviceCoordsIter<'_>, SourceError> {
        Ok(Box::new(self.devices.iter().map(|device| {
            self.source
                .physical_coordinates_for_device(device)
                .map(Some)
        })))
    }

    fn capture_devices(&self) -> Result<Vec<D>, SourceError> {
        Ok(self.devices.to_vec())
    }

    fn coordinates_for_devices<'b>(
        &'b self,
        devices: &'b [D],
    ) -> Result<DeviceCoordsIter<'b>, SourceError> {
        Ok(Box::new(devices.iter().map(|device| {
            self.source
                .physical_coordinates_for_device(device)
                .map(Some)
        })))
    }

    fn device_len(&self) -> Result<usize, SourceError> {
        Ok(self.devices.len())
    }

    fn as_device_grid_in_order(&self, devices: &[D]) -> Result<DeviceGrid<D>, SourceError> {
        DeviceGrid::from_vec(devices.to_vec(), &[devices.len()])
    }
}

impl<'a, I: ?Sized, D> PhysicalDeviceInput<D> for HybridGranuleInput<'a, I, D>
where
    I: CreateDeviceMeshInput<D>,
    D: Clone + DeviceKindInput + 'static,
{
    fn first_device_kind(&self) -> Result<String, SourceError> {
        self.devices
            .first()
            .ok_or_else(|| index_error("list index out of range"))?
            .device_kind()
            .map(|kind| kind.unwrap_or_default())
    }

    fn physical_coordinates(&self) -> Result<PhysicalCoordsIter<'_>, SourceError> {
        Ok(Box::new(self.devices.iter().map(|device| {
            self.source.physical_coordinates_for_device(device)
        })))
    }

    fn physical_core_on_chip(&self) -> Result<PhysicalCoreIter<'_>, SourceError> {
        Ok(Box::new(self.devices.iter().map(|device| {
            self.source.physical_core_on_chip_for_device(device)
        })))
    }

    fn physical_placements(&self) -> Result<PhysicalPlacementIter<'_, D>, SourceError> {
        Ok(Box::new(self.devices.iter().cloned().map(Ok)))
    }

    fn physical_coordinates_for_device(&self, device: &D) -> Result<Vec<BigInt>, SourceError> {
        self.source.physical_coordinates_for_device(device)
    }

    fn physical_core_on_chip_for_device(&self, device: &D) -> Result<BigInt, SourceError> {
        self.source.physical_core_on_chip_for_device(device)
    }

    fn physical_core_for_device(&self, device: &D) -> Result<BigInt, SourceError> {
        self.source.physical_core_for_device(device)
    }

    fn physical_device_repr(&self, device: &D) -> Result<String, SourceError> {
        self.source.physical_device_repr(device)
    }

    fn physical_device_representations(&self) -> Result<Vec<String>, SourceError> {
        self.devices
            .iter()
            .map(|device| self.source.physical_device_repr(device))
            .collect()
    }

    fn physical_compare_none(&self, device: &D) -> Result<bool, SourceError> {
        self.source.physical_compare_none(device)
    }
}

impl<'a, I: ?Sized, D> CreateDeviceMeshInput<D> for HybridGranuleInput<'a, I, D>
where
    I: CreateDeviceMeshInput<D>,
    D: Clone + DeviceKindInput + 'static,
{
    fn last_device(&self) -> Result<D, SourceError> {
        self.devices
            .last()
            .cloned()
            .ok_or_else(|| index_error("list index out of range"))
    }

    fn device_platform(&self, device: &D) -> Result<String, SourceError> {
        self.source.device_platform(device)
    }

    fn device_id(&self, device: &D) -> Result<BigInt, SourceError> {
        self.source.device_id(device)
    }
}

fn population_matches_len(population: &PhysicalPopulation, length: usize) -> bool {
    match population {
        PhysicalPopulation::Signed(value) => i128::from(*value) == length as i128,
        PhysicalPopulation::Unsigned(value) => u128::from(*value) == length as u128,
        PhysicalPopulation::Float(value) => *value == length as f64,
        PhysicalPopulation::Object(value) => value == &BigInt::from(length),
    }
}

fn hybrid_block_array<D: Clone>(mesh: &DeviceGrid<D>) -> Result<ArrayD<D>, SourceError> {
    let values = mesh.to_vec()?;
    ArrayD::from_shape_vec(IxDyn(mesh.shape()), values)
        .map_err(|error| source_value_error(error.to_string()))
}

fn hybrid_block_tree<D: Clone>(
    leaves: &[ArrayD<D>],
    dcn_shape: &[usize],
    depth: usize,
    leaf_index: &mut usize,
    result_rank: usize,
    dcn_rank: usize,
) -> Result<ArrayD<D>, SourceError> {
    if depth == dcn_rank {
        let leaf = leaves
            .get(*leaf_index)
            .ok_or_else(|| source_value_error("hybrid block leaf count mismatch"))?
            .clone();
        *leaf_index += 1;
        if leaf.ndim() == result_rank {
            return Ok(leaf);
        }
        let mut padded_shape = vec![1; result_rank - leaf.ndim()];
        padded_shape.extend_from_slice(leaf.shape());
        return leaf
            .into_shape_with_order(IxDyn(&padded_shape))
            .map_err(|error| source_value_error(error.to_string()));
    }

    let children = dcn_shape
        .get(depth)
        .copied()
        .ok_or_else(|| source_value_error("hybrid block nesting depth mismatch"))?;
    let mut nested = Vec::with_capacity(children);
    for _ in 0..children {
        nested.push(hybrid_block_tree(
            leaves,
            dcn_shape,
            depth + 1,
            leaf_index,
            result_rank,
            dcn_rank,
        )?);
    }
    let axis = result_rank - dcn_rank + depth;
    let views = nested.iter().map(|array| array.view()).collect::<Vec<_>>();
    concatenate(Axis(axis), &views).map_err(|error| source_value_error(error.to_string()))
}

/// Construct a hybrid mesh from an explicit provider-backed device sequence.
///
/// Granules are grouped in source order, optionally sorted by their source key,
/// and each group is passed through the same `create_device_mesh` core as the
/// ordinary public path. Use [`create_hybrid_device_mesh_for_backend`] for a
/// real PJRT backend.
pub fn create_hybrid_device_mesh<MS, DS, I, D>(
    mesh_shape: &MS,
    dcn_mesh_shape: &DS,
    devices: &I,
    process_is_granule: bool,
    should_sort_granules_by_key: bool,
    allow_split_physical_axes: bool,
) -> Result<DeviceGrid<D>, SourceError>
where
    MS: MeshShapeInput + ?Sized,
    DS: MeshShapeInput + ?Sized,
    I: HybridDeviceMeshInput<D> + ?Sized,
    D: Clone + DeviceKindInput + 'static,
{
    let first_device = devices.first_device()?;
    let attr = if process_is_granule {
        "process_index"
    } else {
        "slice_index"
    };
    match devices.hybrid_granule_key(&first_device, process_is_granule) {
        Ok(_) => {}
        Err(SourceError {
            class: SourceErrorClass::AttributeError,
            ..
        }) => {
            let diagnostic_device = devices.first_device()?;
            let device_repr = devices.physical_device_repr(&diagnostic_device)?;
            return Err(source_value_error(format!(
                "Device {device_repr} does not have attribute {attr}. See `process_is_granule` option."
            )));
        }
        Err(error) => return Err(error),
    }

    let captured_devices = devices.capture_devices()?;
    let mut granule_dict = IndexMap::<BigInt, Vec<D>>::new();
    for device in &captured_devices {
        let key = devices.hybrid_granule_key(device, process_is_granule)?;
        granule_dict.entry(key).or_default().push(device.clone());
    }
    let granules = if should_sort_granules_by_key {
        let mut keys = granule_dict.keys().cloned().collect::<Vec<_>>();
        keys.sort();
        keys.into_iter()
            .map(|key| granule_dict.get(&key).cloned().unwrap_or_default())
            .collect::<Vec<_>>()
    } else {
        granule_dict.into_values().collect::<Vec<_>>()
    };

    let dcn_shape = dcn_mesh_shape.shape_values()?;
    let dcn_population = numpy_population_product(&dcn_shape, &BigInt::from(1_u8))?;
    if !population_matches_len(&dcn_population, granules.len()) {
        let repr = dcn_mesh_shape.source_repr()?;
        return Err(source_value_error(format!(
            "Number of slices {} must equal the product of dcn_mesh_shape {repr}",
            granules.len()
        )));
    }
    let registry = device_kind_handler_dict();
    let per_granule_meshes = granules
        .iter()
        .map(|granule| {
            let registry = registry.clone();
            let granule_input = HybridGranuleInput {
                source: devices,
                devices: granule,
            };
            let new_mesh_shape = match mesh_shape.canonical_axis_sizes()? {
                Some(values) => values,
                None => {
                    let source_repr = mesh_shape.source_repr()?;
                    return Err(source_value_error(format!(
                        "`mesh_shape` passed to `create_device_mesh` should be a sequence of ints. Got {source_repr}"
                    )));
                }
            };
            create_device_mesh_with_shape(
                &new_mesh_shape,
                &granule_input,
                false,
                allow_split_physical_axes,
                move |kind, shape, provider, contiguous| {
                    registry_dispatch(&registry, kind, shape, provider, contiguous)
                },
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    let dcn_shape = dcn_mesh_shape.shape_values()?;
    let dcn_shape_usizes = shape_usizes(&dcn_shape, granules.len())?;
    if dcn_shape_usizes.is_empty() {
        return per_granule_meshes
            .into_iter()
            .next()
            .ok_or_else(|| index_error("list index out of range"));
    }
    let leaves = per_granule_meshes
        .iter()
        .map(hybrid_block_array)
        .collect::<Result<Vec<_>, _>>()?;
    let inner_rank = leaves.iter().map(ArrayD::ndim).max().unwrap_or(0);
    let result_rank = inner_rank.max(dcn_shape_usizes.len());
    let mut leaf_index = 0;
    let assembled = hybrid_block_tree(
        &leaves,
        &dcn_shape_usizes,
        0,
        &mut leaf_index,
        result_rank,
        dcn_shape_usizes.len(),
    )?;
    if leaf_index != leaves.len() {
        return Err(source_value_error("hybrid block leaf count mismatch"));
    }
    let assembled = assembled.as_standard_layout().to_owned();
    let output_shape = assembled.shape().to_vec();
    let values = assembled.into_raw_vec_and_offset().0;
    DeviceGrid::from_vec(values, &output_shape)
}

/// Create a hybrid mesh from devices owned by a real PJRT backend.
pub fn create_hybrid_device_mesh_for_backend<MS, DS>(
    mesh_shape: &MS,
    dcn_mesh_shape: &DS,
    backend: &crate::_src::xla_bridge::PjrtBackend,
    process_is_granule: bool,
    should_sort_granules_by_key: bool,
    allow_split_physical_axes: bool,
) -> Result<DeviceGrid<PjrtDevice>, SourceError>
where
    MS: MeshShapeInput + ?Sized,
    DS: MeshShapeInput + ?Sized,
{
    let devices = backend.devices().map_err(|error| {
        SourceError::with_cause(
            SourceErrorClass::RuntimeError,
            format!("xla_bridge devices failed: {error}"),
            error,
        )
    })?;
    let provider = PjrtDeviceMeshInput::new(&devices);
    create_hybrid_device_mesh(
        mesh_shape,
        dcn_mesh_shape,
        &provider,
        process_is_granule,
        should_sort_granules_by_key,
        allow_split_physical_axes,
    )
}

pub fn _get_prime_factors(mut x: BigInt) -> Result<Vec<BigInt>, SourceError> {
    if x <= BigInt::from(0_u8) {
        return Err(SourceError::new(SourceErrorClass::AssertionError, ""));
    }

    let mut factors = Vec::new();
    let mut prime = BigInt::from(2_u8);
    while &prime * &prime <= x {
        while &x % &prime == BigInt::from(0_u8) {
            factors.push(prime.clone());
            x /= &prime;
        }
        prime += 1_u8;
    }
    if x > BigInt::from(1_u8) {
        factors.push(x);
    }
    Ok(factors)
}

fn index_combinations(values: &[usize], choose: usize) -> Vec<Vec<usize>> {
    fn visit(
        values: &[usize],
        choose: usize,
        start: usize,
        current: &mut Vec<usize>,
        output: &mut Vec<Vec<usize>>,
    ) {
        if current.len() == choose {
            output.push(current.clone());
            return;
        }
        let needed = choose - current.len();
        if values.len().saturating_sub(start) < needed {
            return;
        }
        for index in start..=values.len() - needed {
            current.push(values[index]);
            visit(values, choose, index + 1, current, output);
            current.pop();
        }
    }

    let mut output = Vec::new();
    if choose == 0 {
        output.push(Vec::new());
    } else if choose <= values.len() {
        visit(values, choose, 0, &mut Vec::new(), &mut output);
    }
    output
}

/// Assign logical axes to an N-D torus without splitting physical axes.
///
/// The two-argument entry point models the source's default
/// `allow_split_physical_axes=False`.  The option-bearing form makes the
/// optional delegation explicit without evaluating either input more than
/// once in its macro.
pub fn _create_device_mesh_for_nd_torus<S, D>(
    physical_mesh: &DeviceGrid<D>,
    mesh_shape: &S,
) -> Result<(DeviceGrid<D>, ndarray::Array2<i64>), SourceError>
where
    S: MeshShapeInput + ?Sized,
    D: Clone + DeviceKindInput,
{
    _create_device_mesh_for_nd_torus_with_options(physical_mesh, mesh_shape, false)
}

/// Option-bearing implementation of `_create_device_mesh_for_nd_torus`.
pub fn _create_device_mesh_for_nd_torus_with_options<S, D>(
    physical_mesh: &DeviceGrid<D>,
    mesh_shape: &S,
    allow_split_physical_axes: bool,
) -> Result<(DeviceGrid<D>, ndarray::Array2<i64>), SourceError>
where
    S: MeshShapeInput + ?Sized,
    D: Clone + DeviceKindInput,
{
    let physical_shape = physical_mesh.shape().to_vec();
    // The source first builds an assignment list by traversing the live
    // sequence, then separately enumerates it after the metadata branch.
    // Keep these phases independent; stateful providers can change or fail
    // between them.
    let initial_shape = mesh_shape.shape_values()?;
    let initial_rank = initial_shape.len();

    // Match the source short-circuit: no device metadata is read for a
    // non-four-dimensional mesh.  Unknown metadata means the priority map is
    // absent, exactly like getattr(device, "device_kind", None).
    let priority_map = if physical_shape.len() == 4 {
        let first_handle = physical_mesh.first_handle()?;
        match first_handle.device_kind() {
            Ok(Some(kind)) if kind == _TPU_7X || kind == _TPU_7 => Some([1_usize, 2, 3, 0]),
            Ok(_)
            | Err(SourceError {
                class: SourceErrorClass::AttributeError,
                ..
            }) => None,
            Err(error) => return Err(error),
        }
    } else {
        None
    };

    let logical_shape = mesh_shape.shape_values()?;
    let mut assignable_physical_mesh = physical_shape.clone();
    let unit = BigInt::from(1_u8);
    let mut axis_assignment = vec![Vec::<usize>::new(); initial_rank];
    for logical_axis_index in (0..logical_shape.len()).rev() {
        let logical_axis_size = &logical_shape[logical_axis_index];
        let mut assigned = false;
        for num_axes in (1..=physical_shape.len()).rev() {
            let mut candidates = index_combinations(
                &(0..assignable_physical_mesh.len()).collect::<Vec<_>>(),
                num_axes,
            );
            if let Some(priority) = priority_map {
                candidates.sort_by_key(|candidate| {
                    let best = candidate
                        .iter()
                        .map(|&index| priority[index])
                        .min()
                        .expect("non-empty candidate");
                    let total = candidate
                        .iter()
                        .map(|&index| priority[index])
                        .sum::<usize>();
                    (best, total)
                });
            }
            for candidate in candidates {
                let candidate_values = candidate
                    .iter()
                    .map(|&index| BigInt::from(assignable_physical_mesh[index]))
                    .collect::<Vec<_>>();
                let candidate_product = numpy_population_product(&candidate_values, &unit)?;
                if physical_population_equals_bigint(&candidate_product, logical_axis_size) {
                    *axis_assignment
                        .get_mut(logical_axis_index)
                        .ok_or_else(|| index_error("list assignment index out of range"))? =
                        candidate.clone();
                    for &index in &candidate {
                        assignable_physical_mesh[index] = 0;
                    }
                    assigned = true;
                    break;
                }
            }
            if assigned {
                break;
            }
        }

        if !assigned && logical_axis_size > &BigInt::from(1_u8) {
            if allow_split_physical_axes {
                return _create_device_mesh_for_nd_torus_splitting_axes(physical_mesh, mesh_shape);
            }
            return Err(SourceError::new(
                SourceErrorClass::NotImplementedError,
                format!(
                    "Failed to find assignment for logical_axis_index {logical_axis_index} of size {logical_axis_size} with remaining assignable mesh {assignable_physical_mesh:?}. The size of each axis in your logical mesh must be equal to the product of some subset of the physical mesh axis sizes. E.g. logical mesh (4, 16) is compatible with physical mesh 4x4x4 since 4=4 and 16=4x4. If you want to split physical axes, set  allow_split_physical_axes to True."
                ),
            ));
        }
    }

    let mut transpose = Vec::new();
    let output_rank = mesh_shape.shape_len()?;
    let mut assignment = ndarray::Array2::from_elem((physical_shape.len(), output_rank), 1_i64);
    for (logical_axis, physical_axes) in axis_assignment.iter().enumerate() {
        for &physical_axis in physical_axes {
            if logical_axis >= output_rank {
                return Err(index_error(format!(
                    "index {logical_axis} is out of bounds for axis 1 with size {output_rank}"
                )));
            }
            assignment[(physical_axis, logical_axis)] =
                i64::try_from(physical_shape[physical_axis]).map_err(|_| {
                    overflow_error("Python integer too large to convert to NumPy int64")
                })?;
            transpose.push(physical_axis);
        }
    }

    let logical_mesh = physical_mesh.transpose(&transpose)?.reshape(mesh_shape)?;
    Ok((logical_mesh, assignment))
}

/// Assign logical axes to a physical torus while allowing physical-axis splits.
pub fn _create_device_mesh_for_nd_torus_splitting_axes<S, D>(
    physical_mesh: &DeviceGrid<D>,
    mesh_shape: &S,
) -> Result<(DeviceGrid<D>, Array2<i64>), SourceError>
where
    S: MeshShapeInput + ?Sized,
    D: Clone,
{
    let physical_shape = physical_mesh.shape();
    let physical_shape_values = physical_shape
        .iter()
        .copied()
        .map(BigInt::from)
        .collect::<Vec<_>>();
    let unit = BigInt::from(1_u8);
    let physical_device_count = numpy_population_product(&physical_shape_values, &unit)?;
    let logical_product_values = mesh_shape.shape_values()?;
    let logical_device_count = numpy_population_product(&logical_product_values, &unit)?;
    if !physical_populations_equal(&physical_device_count, &logical_device_count) {
        return Err(source_value_error(format!(
            "The number of devices in physical mesh {} does not match the number of devices in logical mesh {}.",
            physical_tuple(&physical_shape_values),
            mesh_shape.shape_repr(&logical_product_values)
        )));
    }

    let logical_shape = mesh_shape.shape_values()?;

    let mut assignment = Array2::from_elem((physical_shape.len(), logical_shape.len()), 1_i64);
    for logical_axis in (0..logical_shape.len()).rev() {
        let logical_axis_size = logical_shape[logical_axis].clone();
        let mut best_assignment = None;
        for candidate in _enumerate_feasible_logical_axis_assignments(
            physical_shape,
            &assignment,
            logical_axis_size,
        ) {
            let candidate = candidate?;
            let is_better = match best_assignment.as_ref() {
                None => true,
                Some(best) => _prefer_first_logical_axis_assignment(
                    &candidate,
                    best,
                    physical_shape,
                    &assignment,
                )?,
            };
            if is_better {
                best_assignment = Some(candidate);
            }
        }
        let best_assignment = best_assignment.ok_or_else(|| {
            SourceError::new(
                SourceErrorClass::TypeError,
                "int() argument must be a string, a bytes-like object or a real number, not 'NoneType'",
            )
        })?;
        for (physical_axis, &value) in best_assignment.iter().enumerate() {
            assignment[(physical_axis, logical_axis)] = value;
        }
    }

    let logical_mesh = _generate_logical_mesh(physical_mesh, &logical_shape, &assignment)?;
    Ok((logical_mesh, assignment))
}

/// Return whether the first logical-axis assignment is preferred by JAX's
/// split-axis heuristics.
///
/// Products are performed as signed `np.int64` products, including wrapping
/// overflow. An empty product has the source NumPy scalar identity (one), so
/// it compares the same as the empty `float64` product in the source routine.
pub fn _prefer_first_logical_axis_assignment(
    x: &Array1<i64>,
    y: &Array1<i64>,
    physical_mesh_shape: &[usize],
    assignment: &Array2<i64>,
) -> Result<bool, SourceError> {
    let product = |values: &[i64]| {
        values
            .iter()
            .copied()
            .fold(1_i64, |total, value| total.wrapping_mul(value))
    };

    let whole_axis_product = |values: &Array1<i64>| -> Result<i64, SourceError> {
        let mut selected = Vec::new();
        for (index, &value) in values.iter().enumerate() {
            let shape = physical_mesh_shape
                .get(index)
                .ok_or_else(|| index_error("tuple index out of range"))?;
            if usize::try_from(value).ok() == Some(*shape) {
                selected.push(value);
            }
        }
        Ok(product(&selected))
    };

    let x_whole_axis_size = whole_axis_product(x)?;
    let y_whole_axis_size = whole_axis_product(y)?;
    if x_whole_axis_size != y_whole_axis_size {
        return Ok(x_whole_axis_size > y_whole_axis_size);
    }

    let whole_axis_count = |values: &Array1<i64>| -> Result<usize, SourceError> {
        let mut count = 0;
        for (index, &value) in values.iter().enumerate() {
            let shape = physical_mesh_shape
                .get(index)
                .ok_or_else(|| index_error("tuple index out of range"))?;
            if usize::try_from(value).ok() == Some(*shape) && value > 1 {
                count += 1;
            }
        }
        Ok(count)
    };

    let x_num_whole_axes = whole_axis_count(x)?;
    let y_num_whole_axes = whole_axis_count(y)?;
    if x_num_whole_axes != y_num_whole_axes {
        return Ok(x_num_whole_axes > y_num_whole_axes);
    }

    // Keep the source's literal predicate. Although the source comment calls
    // this a non-overlap score, it multiplies candidate entries at indices
    // whose already-assigned row product is greater than one.
    let assigned_physical_mesh_shape = assignment
        .axis_iter(Axis(0))
        .map(|row| product(&row.iter().copied().collect::<Vec<_>>()))
        .collect::<Vec<_>>();
    let selected_product = |values: &Array1<i64>| -> Result<i64, SourceError> {
        let mut selected = Vec::new();
        for (index, &value) in values.iter().enumerate() {
            if *assigned_physical_mesh_shape.get(index).ok_or_else(|| {
                index_error(format!(
                    "index {index} is out of bounds for axis 0 with size {}",
                    assigned_physical_mesh_shape.len()
                ))
            })? > 1
            {
                selected.push(value);
            }
        }
        Ok(product(&selected))
    };

    let x_non_overlapping_axis_size = selected_product(x)?;
    let y_non_overlapping_axis_size = selected_product(y)?;
    if x_non_overlapping_axis_size != y_non_overlapping_axis_size {
        return Ok(x_non_overlapping_axis_size > y_non_overlapping_axis_size);
    }

    Ok(x.iter().cmp(y.iter()).is_gt())
}

/// Generate a logical device mesh from a physical mesh and int64 assignment.
///
/// Label construction, physical reshape, stable triple sort, transpose, and
/// final reshape intentionally follow `_generate_logical_mesh` order.
pub fn _generate_logical_mesh<S, D>(
    physical_mesh: &DeviceGrid<D>,
    logical_mesh_shape: &S,
    assignment: &Array2<i64>,
) -> Result<DeviceGrid<D>, SourceError>
where
    S: MeshShapeInput + ?Sized,
    D: Clone,
{
    let physical_rank = physical_mesh.shape().len();
    let assignment_shape = assignment.raw_dim();

    let physical_rank_i64 = i64::try_from(physical_rank)
        .map_err(|_| overflow_error("physical mesh rank does not fit in int64"))?;

    let broadcast_error = |source_shape: [usize; 2]| {
        let source_shape = source_shape
            .into_iter()
            .map(BigInt::from)
            .collect::<Vec<_>>();
        let requested_shape = [assignment_shape[0], assignment_shape[1]]
            .into_iter()
            .map(BigInt::from)
            .collect::<Vec<_>>();
        source_value_error(format!(
            "operands could not be broadcast together with remapped shapes [original->remapped]: {} and requested shape {}",
            shape_tuple(&source_shape),
            shape_tuple(&requested_shape)
        ))
    };

    let physical_indices = Array1::from_iter(0_i64..physical_rank_i64)
        .insert_axis(Axis(1))
        .broadcast(assignment_shape)
        .ok_or_else(|| broadcast_error([physical_rank, 1]))?
        .iter()
        .copied()
        .collect::<Vec<_>>();
    // Match the source's observable order: the physical broadcast is complete
    // before a fallible logical-shape provider is probed.
    let logical_rank = logical_mesh_shape.shape_len()?;
    let logical_rank_i64 = i64::try_from(logical_rank)
        .map_err(|_| overflow_error("logical mesh rank does not fit in int64"))?;
    let logical_indices = Array1::from_iter(0_i64..logical_rank_i64)
        .insert_axis(Axis(0))
        .broadcast(assignment_shape)
        .ok_or_else(|| broadcast_error([1, logical_rank]))?
        .iter()
        .copied()
        .collect::<Vec<_>>();

    let assignment_values = assignment
        .as_standard_layout()
        .iter()
        .copied()
        .map(BigInt::from)
        .collect::<Vec<_>>();
    let reshaped = physical_mesh.reshape(&assignment_values)?;

    let mut triples = logical_indices
        .into_iter()
        .zip(physical_indices)
        .enumerate()
        .map(|(original_position, (logical_axis, physical_axis))| {
            (logical_axis, physical_axis, original_position)
        })
        .collect::<Vec<_>>();
    if triples.is_empty() {
        return Err(source_value_error(
            "not enough values to unpack (expected 3, got 0)",
        ));
    }
    triples.sort();
    let transpose_axes = triples
        .into_iter()
        .map(|(_, _, original_position)| original_position)
        .collect::<Vec<_>>();
    let transposed = reshaped.transpose(&transpose_axes)?;

    let logical_shape_values = logical_mesh_shape.shape_values()?;
    transposed.reshape(&logical_shape_values)
}

