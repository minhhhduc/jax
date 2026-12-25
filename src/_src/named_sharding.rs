//! Port of `jax/_src/named_sharding.py` (re-exporting `NamedSharding` and `UNSPECIFIED`).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use crate::_src::core::CoreIrError;
use crate::_src::mesh::{Mesh, MeshDevice};
use crate::_src::partition_spec::{Partition, PartitionInput, PartitionSpec};
use crate::_src::sharding::Sharding;

pub use crate::_src::sharding::NamedSharding;
pub use crate::_src::sharding_impls::{is_unspecified, UnspecifiedValue, UNSPECIFIED};

/// Source `_named_shard_shape`: compute per-device shape at the array boundary.
pub fn named_shard_shape<D: MeshDevice>(
    sharding: &NamedSharding<D>,
    shape: &[usize],
) -> Result<Vec<usize>, CoreIrError> {
    sharding.shard_shape(shape)
}

/// Validate a `NamedSharding` partition spec without constructing a runtime array.
pub fn check_pspec<D: MeshDevice + Clone>(
    mesh: &Mesh<D>,
    spec: &PartitionSpec,
) -> Result<(), CoreIrError> {
    let (partitions, unreduced, reduced, unreduced_kind) = spec.new_args_ex();
    let owned = PartitionSpec::create(partitions, unreduced, reduced, unreduced_kind)
        .map_err(CoreIrError::Source)?;
    NamedSharding::new(mesh.clone(), owned, None).map(|_| ())
}

pub fn strip_trailing_nones(spec: &PartitionSpec) -> Vec<Partition> {
    let mut partitions = spec.partitions().to_vec();
    while matches!(partitions.last(), Some(Partition::None)) {
        partitions.pop();
    }
    partitions
}

pub fn flatten_spec(spec: &PartitionSpec) -> Vec<Partition> {
    spec.partitions()
        .iter()
        .flat_map(|partition| match partition {
            Partition::Axes(axes) => axes
                .iter()
                .cloned()
                .map(Partition::Axis)
                .collect::<Vec<_>>(),
            partition => vec![partition.clone()],
        })
        .collect()
}

pub fn flatten_spec_no_none(spec: &PartitionSpec) -> Vec<Partition> {
    flatten_spec(spec)
        .into_iter()
        .filter(|partition| !matches!(partition, Partition::None))
        .collect()
}

pub fn get_array_mapping(spec: &PartitionSpec) -> BTreeMap<String, usize> {
    let mut mapping = BTreeMap::new();
    for (index, partition) in spec.partitions().iter().enumerate() {
        let axes = match partition {
            Partition::Axis(axis) => std::slice::from_ref(axis),
            Partition::Axes(axes) => axes.as_slice(),
            Partition::None | Partition::Unconstrained => continue,
        };
        for axis in axes {
            mapping.insert(axis.clone(), index);
        }
    }
    mapping
}

pub fn get_replicated_axes<D>(spec: &PartitionSpec, mesh: &Mesh<D>) -> BTreeSet<String> {
    let used = flatten_spec_no_none(spec)
        .into_iter()
        .filter_map(|partition| match partition {
            Partition::Axis(axis) => Some(axis),
            Partition::None | Partition::Unconstrained | Partition::Axes(_) => None,
        })
        .collect::<BTreeSet<_>>();
    mesh.axis_names()
        .iter()
        .filter(|axis| !used.contains(*axis))
        .filter(|axis| !spec.unreduced().contains(*axis))
        .filter(|axis| !spec.reduced().contains(*axis))
        .cloned()
        .collect()
}

pub fn remove_size_one_mesh_axis_from_spec<D: MeshDevice + Clone>(
    spec: &PartitionSpec,
    mesh: &Mesh<D>,
) -> Result<Arc<PartitionSpec>, crate::_src::core::SourceError> {
    let size = |axis: &str| {
        mesh.axis_names()
            .iter()
            .position(|name| name == axis)
            .map(|index| mesh.axis_sizes()[index])
            .unwrap_or(0)
    };
    let partitions = spec
        .partitions()
        .iter()
        .map(|partition| match partition {
            Partition::None => PartitionInput::None,
            Partition::Unconstrained => PartitionInput::Unconstrained,
            Partition::Axis(axis) if size(axis) == 1 => PartitionInput::None,
            Partition::Axis(axis) => PartitionInput::Axis(axis.clone()),
            Partition::Axes(axes) => {
                PartitionInput::Axes(axes.iter().filter(|axis| size(axis) != 1).cloned().collect())
            }
        })
        .collect();
    let unreduced: BTreeSet<String> = spec
        .unreduced()
        .iter()
        .filter(|axis| size(axis) != 1)
        .cloned()
        .collect();
    let reduced: BTreeSet<String> = spec
        .reduced()
        .iter()
        .filter(|axis| size(axis) != 1)
        .cloned()
        .collect();
    let kind = (!unreduced.is_empty()).then_some(spec.unreduced_kind()).flatten();
    PartitionSpec::new(partitions, unreduced, reduced, kind)
}

pub fn get_non_one_sized_mesh_spec<D: MeshDevice + Clone>(
    mesh: &Mesh<D>,
    spec: &PartitionSpec,
) -> Result<(Mesh<D>, Arc<PartitionSpec>), crate::_src::core::SourceError> {
    let keep = mesh
        .axis_names()
        .iter()
        .zip(mesh.axis_sizes())
        .enumerate()
        .filter_map(|(index, (name, size))| (*size != 1).then_some((index, name.clone())))
        .collect::<Vec<_>>();
    let devices_shape = keep
        .iter()
        .map(|(index, _)| mesh.axis_sizes()[*index])
        .collect();
    let axis_types = keep
        .iter()
        .map(|(index, _)| mesh.axis_types()[*index])
        .collect::<Vec<_>>();
    let devices = mesh.devices().devices().to_vec();
    let new_mesh = Mesh::new(
        crate::_src::mesh::MeshDevices::new(devices_shape, devices)?,
        keep.into_iter().map(|(_, name)| name).collect(),
        Some(&axis_types),
    )?;
    Ok((new_mesh, remove_size_one_mesh_axis_from_spec(spec, mesh)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::_src::mesh::{AxisType, MeshDevices};
    use num_bigint::BigInt;

    #[derive(Clone, Debug)]
    struct TestDev(i64);

    impl MeshDevice for TestDev {
        fn id(&self) -> BigInt {
            BigInt::from(self.0)
        }
        fn platform(&self) -> String {
            "cpu".to_owned()
        }
        fn process_index(&self) -> BigInt {
            BigInt::from(0)
        }
        fn is_local(&self) -> bool {
            true
        }
        fn device_kind(&self) -> String {
            "cpu".to_owned()
        }
        fn num_cores(&self) -> Option<BigInt> {
            None
        }
    }

    #[test]
    fn get_non_one_sized_mesh_spec_preserves_axis_types() {
        let mesh = Mesh::new(
            MeshDevices::new(vec![1, 2], vec![TestDev(0), TestDev(1)]).unwrap(),
            vec!["a".to_owned(), "b".to_owned()],
            Some(&[AxisType::Explicit, AxisType::Manual]),
        )
        .unwrap();
        let spec = PartitionSpec::new(
            vec![
                PartitionInput::Axis("a".to_owned()),
                PartitionInput::Axis("b".to_owned()),
            ],
            BTreeSet::new(),
            BTreeSet::new(),
            None,
        )
        .unwrap();
        let (new_mesh, new_spec) = get_non_one_sized_mesh_spec(&mesh, &spec).unwrap();
        assert_eq!(new_mesh.axis_names(), &["b".to_owned()]);
        assert_eq!(new_mesh.axis_sizes(), &[2]);
        assert_eq!(new_mesh.axis_types(), &[AxisType::Manual]);
        assert_eq!(
            new_spec.partitions(),
            &[Partition::None, Partition::Axis("b".to_owned())]
        );
    }
}
