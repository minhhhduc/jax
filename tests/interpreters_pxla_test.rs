use jax::_src::interpreters::pxla::MeshExecutableInfo;

#[test]
fn mesh_executable_info_validates_topology() {
    let info = MeshExecutableInfo::new(2, 4).unwrap();
    assert_eq!(info.num_replicas, 2);
    assert_eq!(info.num_partitions, 4);
    assert_eq!(info.num_devices, 8);

    assert!(MeshExecutableInfo::new(0, 2).is_err());
    assert!(MeshExecutableInfo::new(2, 0).is_err());
    assert!(MeshExecutableInfo::new(usize::MAX, 2).is_err());
}
