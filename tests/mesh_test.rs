//! Tests for `src/_src/mesh.rs` (upstream `jax/_src/mesh.py`).

use num_bigint::BigInt;

use jax::_src::core::SourceErrorClass;
use jax::_src::mesh::{
    AbstractMesh, AxisType, Mesh, MeshAxisMeta, MeshDevice, MeshDevices, all_axis_types_match,
    any_axis_types_match, normalize_axis_types,
};

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct FakeDevice {
    id: i64,
    local: bool,
    platform: &'static str,
}

impl MeshDevice for FakeDevice {
    fn id(&self) -> BigInt {
        BigInt::from(self.id)
    }
    fn platform(&self) -> String {
        self.platform.to_owned()
    }
    fn process_index(&self) -> BigInt {
        if self.local {
            BigInt::from(0)
        } else {
            BigInt::from(1)
        }
    }
    fn is_local(&self) -> bool {
        self.local
    }
    fn device_kind(&self) -> String {
        "FakeDevice".to_owned()
    }
    fn num_cores(&self) -> Option<BigInt> {
        Some(BigInt::from(2))
    }
}

fn device(id: i64, local: bool) -> FakeDevice {
    FakeDevice {
        id,
        local,
        platform: "cpu",
    }
}

fn names(values: &[&str]) -> Vec<String> {
    values.iter().map(|value| (*value).to_owned()).collect()
}

#[test]
fn axis_type_normalization_and_helpers() {
    assert_eq!(AxisType::Auto.to_string(), "Auto");
    assert_eq!(AxisType::Explicit.to_string(), "Explicit");
    assert_eq!(AxisType::Manual.to_string(), "Manual");

    let axis_names = names(&["x", "y"]);
    assert_eq!(
        normalize_axis_types(&axis_names, None, AxisType::Explicit).unwrap(),
        vec![AxisType::Explicit, AxisType::Explicit]
    );
    let error =
        normalize_axis_types(&axis_names, Some(&[AxisType::Auto]), AxisType::Auto).unwrap_err();
    assert_eq!(error.class(), SourceErrorClass::ValueError);
    assert_eq!(
        error.message(),
        "Number of axis names should match the number of axis_types. Got \
         axis_names=('x', 'y') and axis_types=(Auto,)"
    );

    assert!(all_axis_types_match(
        &[AxisType::Manual, AxisType::Manual],
        AxisType::Manual
    ));
    assert!(!all_axis_types_match(&[], AxisType::Manual));
    assert!(!all_axis_types_match(&[AxisType::Manual], AxisType::Auto));
    assert!(any_axis_types_match(
        &[AxisType::Auto, AxisType::Manual],
        AxisType::Manual
    ));
    assert!(!any_axis_types_match(&[], AxisType::Manual));
}

#[test]
fn mesh_axis_meta_derives_axis_views() {
    let meta = MeshAxisMeta::new(
        names(&["x", "y", "z"]),
        vec![AxisType::Auto, AxisType::Explicit, AxisType::Manual],
    );
    assert_eq!(meta.auto_axes(), names(&["x"]));
    assert_eq!(meta.explicit_axes(), names(&["y"]));
    assert_eq!(meta.manual_axes(), names(&["z"]));
    assert!(!meta.are_all_axes_auto());
    assert!(!meta.are_all_axes_manual());
    assert!(!meta.are_all_axes_explicit());
    assert!(meta.any_axis_auto());
    assert!(meta.any_axis_explicit());
    assert!(meta.any_axis_manual());
    assert!(meta.any_axis_auto_or_manual());
    assert!(!meta.are_all_axes_auto_or_manual());
    assert!(!meta.are_all_axes_explicit_or_manual());
    assert_eq!(
        meta.name_to_type(),
        vec![
            ("x".to_owned(), AxisType::Auto),
            ("y".to_owned(), AxisType::Explicit),
            ("z".to_owned(), AxisType::Manual),
        ]
    );

    let explicit = MeshAxisMeta::new(names(&["x", "y"]), vec![AxisType::Explicit; 2]);
    assert!(explicit.are_all_axes_explicit());
    assert!(explicit.are_all_axes_explicit_or_manual());
    assert!(!explicit.any_axis_auto());

    let empty = MeshAxisMeta::new(Vec::new(), Vec::new());
    assert!(empty.auto_axes().is_empty());
    assert!(!empty.are_all_axes_auto_or_manual());
    assert!(!empty.any_axis_auto_or_manual());
}

#[test]
fn abstract_mesh_reports_axis_shape_and_size() {
    let mesh = AbstractMesh::new(
        vec![BigInt::from(2), BigInt::from(3)],
        names(&["x", "y"]),
        None,
        None,
    )
    .unwrap();
    assert_eq!(mesh.size(), &BigInt::from(6));
    assert!(!mesh.empty());
    assert_eq!(mesh.axis_types(), &[AxisType::Explicit, AxisType::Explicit]);
    assert_eq!(
        mesh.shape_tuple().unwrap(),
        vec![
            ("x".to_owned(), BigInt::from(2)),
            ("y".to_owned(), BigInt::from(3))
        ]
    );
    assert_eq!(
        mesh.to_string(),
        "AbstractMesh('x': 2, 'y': 3, axis_types=(Explicit, Explicit))"
    );

    let empty = AbstractMesh::empty_abstract_mesh();
    assert!(empty.empty());
    assert_eq!(empty.size(), &BigInt::from(0));
    assert_eq!(empty.shape_tuple().unwrap(), Vec::new());
    assert_eq!(empty.to_string(), "AbstractMesh((), axis_types=())");

    let mismatched =
        AbstractMesh::new(vec![BigInt::from(2)], names(&["x", "y"]), None, None).unwrap();
    let error = mismatched.shape_tuple().unwrap_err();
    assert_eq!(error.class(), SourceErrorClass::ValueError);
    assert_eq!(
        error.message(),
        "zip() argument 2 is shorter than argument 1"
    );
}

#[test]
fn abstract_mesh_updates_and_forbidden_device_accessors() {
    let mesh = AbstractMesh::new(
        vec![BigInt::from(2)],
        names(&["x"]),
        Some(&[AxisType::Auto]),
        None,
    )
    .unwrap();
    assert_eq!(mesh.axis_types(), &[AxisType::Auto]);

    let updated = mesh
        .update_axis_types(&[("x".to_owned(), AxisType::Manual)])
        .unwrap();
    assert_eq!(updated.axis_types(), &[AxisType::Manual]);
    assert_eq!(updated.axis_sizes(), mesh.axis_sizes());
    let untouched = mesh
        .update_axis_types(&[("y".to_owned(), AxisType::Manual)])
        .unwrap();
    assert_eq!(untouched.axis_types(), &[AxisType::Auto]);

    let resized = mesh
        .update(Some(vec![BigInt::from(4)]), None, None, None)
        .unwrap();
    assert_eq!(resized.size(), &BigInt::from(4));
    assert_eq!(resized.axis_types(), &[AxisType::Auto]);

    for error in [
        mesh.devices_error(),
        mesh.device_ids_error(),
        mesh.is_multi_process_error(),
        mesh.local_devices_error(),
        mesh.local_mesh_error(),
        mesh.enter_error(),
        mesh.exit_error(),
    ] {
        assert_eq!(error.class(), SourceErrorClass::ValueError);
        assert!(
            error
                .message()
                .starts_with("AbstractMesh does not implement ")
        );
    }
    assert_eq!(
        mesh.devices_error().message(),
        "AbstractMesh does not implement devices"
    );
}

#[test]
fn mesh_abstract_context_size_contract() {
    let previous = AbstractMesh::new(vec![BigInt::from(2)], names(&["x"]), None, None).unwrap();
    let same_size = AbstractMesh::new(
        vec![BigInt::from(1), BigInt::from(2)],
        names(&["x", "y"]),
        None,
        None,
    )
    .unwrap();
    let different_size =
        AbstractMesh::new(vec![BigInt::from(3)], names(&["x"]), None, None).unwrap();
    let empty = AbstractMesh::empty_abstract_mesh();

    assert!(previous.validate_context_swap(&same_size).is_ok());
    assert!(previous.validate_context_swap(&empty).is_ok());
    assert!(empty.validate_context_swap(&previous).is_ok());
    let error = previous.validate_context_swap(&different_size).unwrap_err();
    assert_eq!(error.class(), SourceErrorClass::ValueError);
    assert!(
        error
            .message()
            .contains("cannot change the size of the mesh")
    );
}

#[test]
fn mesh_validates_device_rank_and_axes() {
    assert!(MeshDevices::<FakeDevice>::new(vec![usize::MAX, 2], Vec::new()).is_err());
    let devices = MeshDevices::new(vec![2, 2], (0..4).map(|id| device(id, id < 2)).collect())
        .expect("dense grid");
    let mesh = Mesh::new(devices, names(&["x", "y"]), None).unwrap();
    assert_eq!(mesh.size(), 4);
    assert!(!mesh.empty());
    assert!(!mesh.is_scalar());
    assert_eq!(mesh.axis_sizes(), &[2, 2]);
    assert_eq!(
        mesh.shape_tuple(),
        vec![("x".to_owned(), 2), ("y".to_owned(), 2)]
    );
    assert_eq!(
        mesh.device_ids(),
        vec![
            BigInt::from(0),
            BigInt::from(1),
            BigInt::from(2),
            BigInt::from(3)
        ]
    );
    assert_eq!(mesh.local_devices().len(), 2);
    assert!(mesh.is_multi_process());
    assert_eq!(mesh.flat_devices().len(), 4);
    assert_eq!(
        mesh.repr(),
        "Mesh(axis_sizes=(2, 2), axis_names=('x', 'y'), axis_types=(Auto, Auto))"
    );
    assert_eq!(
        mesh.to_string(),
        "Mesh('x': 2, 'y': 2, axis_types=(Auto, Auto))"
    );

    let error = Mesh::new(
        MeshDevices::flat(vec![device(0, true)]),
        names(&["x", "y"]),
        None,
    )
    .unwrap_err();
    assert_eq!(error.class(), SourceErrorClass::ValueError);
    assert_eq!(
        error.message(),
        "Mesh requires the ndim of its first argument (`devices`) to equal the \
         length of its second argument (`axis_names`), but got devices.ndim == 1 \
         and len(axis_names) == 2."
    );

    let error = Mesh::new(
        MeshDevices::new(vec![2], vec![device(0, true), device(1, true)]).unwrap(),
        names(&["x", "y"]),
        None,
    )
    .unwrap_err();
    assert_eq!(error.class(), SourceErrorClass::ValueError);
}

#[test]
fn mesh_local_subcube_preserves_shape_and_rejects_noncontiguous_hosts() {
    let mesh = Mesh::new(
        MeshDevices::new(vec![2, 2], (0..4).map(|id| device(id, id < 2)).collect())
            .unwrap(),
        names(&["x", "y"]),
        None,
    )
    .unwrap();
    let local = mesh.local_mesh_for_process(&BigInt::from(0)).unwrap();
    assert_eq!(local.axis_sizes(), &[1, 2]);
    assert_eq!(local.device_ids(), vec![BigInt::from(0), BigInt::from(1)]);

    let diagonal = Mesh::new(
        MeshDevices::new(
            vec![2, 2],
            vec![device(0, true), device(1, false), device(2, false), device(3, true)],
        )
        .unwrap(),
        names(&["x", "y"]),
        None,
    )
    .unwrap();
    assert!(diagonal
        .local_mesh_for_process(&BigInt::from(0))
        .unwrap_err()
        .message()
        .contains("contiguous subcube"));
}

#[test]
fn mesh_updates_scalar_empty_and_abstract_views() {
    let devices = MeshDevices::new(vec![2], vec![device(0, true), device(1, true)]).unwrap();
    let mesh = Mesh::new(devices, names(&["x"]), Some(&[AxisType::Explicit])).unwrap();
    assert!(!mesh.is_multi_process());

    let renamed = mesh.update(None, Some(names(&["y"])), None).unwrap();
    assert_eq!(renamed.axis_names(), &names(&["y"]));
    assert_eq!(renamed.axis_types(), &[AxisType::Explicit]);
    assert_eq!(renamed.abstract_mesh().axis_types(), [AxisType::Explicit]);

    let scalar = Mesh::new(
        MeshDevices::new(Vec::new(), vec![device(0, true)]).unwrap(),
        Vec::new(),
        None,
    )
    .unwrap();
    assert!(scalar.is_scalar());
    assert_eq!(scalar.size(), 1);
    assert_eq!(
        scalar.repr(),
        "Mesh(axis_sizes=(), axis_names=(), axis_types=())"
    );

    let empty = Mesh::<FakeDevice>::empty_concrete_mesh();
    assert!(empty.empty());
    assert_eq!(empty.repr(), "Mesh(axis_sizes=(), axis_names=())");
    assert_eq!(empty.to_string(), "Mesh()");
    assert!(!empty.is_scalar());

    let abstracted = mesh.abstract_mesh();
    assert_eq!(abstracted.axis_names(), &names(&["x"]));
    assert_eq!(abstracted.axis_sizes(), &[BigInt::from(2)]);
    // The fake device platform is `cpu`, so `num_cores` is not read.
    assert_eq!(
        abstracted.abstract_device(),
        Some(&jax::_src::mesh::AbstractDevice::new(
            "FakeDevice",
            None,
            "cpu"
        ))
    );
}

#[test]
fn mesh_devices_equality_and_hash_follow_shape_and_values() {
    let left = MeshDevices::new(vec![2], vec![device(0, true), device(1, false)]).unwrap();
    let same = MeshDevices::new(vec![2], vec![device(0, true), device(1, false)]).unwrap();
    let flat = MeshDevices::flat(vec![device(0, true), device(1, false)]);
    assert_eq!(left, same);
    assert_eq!(left, flat);
    assert_eq!(left.size(), 2);
    assert_eq!(left.shape(), &[2]);

    let reordered = MeshDevices::new(vec![2], vec![device(1, false), device(0, true)]).unwrap();
    assert_ne!(left, reordered);
}
