use jax::_src::core::{SourceError, SourceErrorClass};
use jax::_src::mesh_utils::{
    _TRAY_2x2_RING_ORDER, _TRAY_RING_ORDER, _tpu_v2_v3_create_device_mesh,
    _v4i_v8i_create_device_mesh, DeviceGrid, DeviceInput, MeshShapeInput,
};
use num_bigint::BigInt;

#[test]
fn tray_orders_match_source() {
    assert_eq!(_TRAY_RING_ORDER, &[0, 1, 2, 3, 6, 7, 4, 5]);
    assert_eq!(_TRAY_2x2_RING_ORDER, &[0, 1, 3, 2]);
}

#[test]
fn v2_v3_eight_device_branch_gathers_then_reshapes() {
    let devices = (0..8).collect::<Vec<_>>();
    let mesh = _tpu_v2_v3_create_device_mesh(&[2, 4], &devices).unwrap();
    assert_eq!(mesh.shape(), &[2, 4]);
    assert_eq!(mesh.to_vec().unwrap(), vec![0, 1, 2, 3, 6, 7, 4, 5]);
}

#[test]
fn v2_v3_last_axis_eight_branch_reshapes_then_gathers_each_row() {
    let devices = (0..16).collect::<Vec<_>>();
    let mesh = _tpu_v2_v3_create_device_mesh(&[2, 8], &devices).unwrap();
    assert_eq!(
        mesh.to_vec().unwrap(),
        vec![0, 1, 2, 3, 6, 7, 4, 5, 8, 9, 10, 11, 14, 15, 12, 13,]
    );
}

#[test]
fn v2_v3_other_shapes_use_reshape_fallback() {
    let devices = (0..6).collect::<Vec<_>>();
    let mesh = _tpu_v2_v3_create_device_mesh(&[2, 3], &devices).unwrap();
    assert_eq!(mesh.shape(), &[2, 3]);
    assert_eq!(mesh.to_vec().unwrap(), devices);
}

#[test]
fn v4i_v8i_four_device_branch_and_none_fallback() {
    let devices = (0..4).collect::<Vec<_>>();
    let mesh = _v4i_v8i_create_device_mesh(&[2, 2], &devices)
        .unwrap()
        .unwrap();
    assert_eq!(mesh.to_vec().unwrap(), vec![0, 1, 3, 2]);
    assert!(
        _v4i_v8i_create_device_mesh(&[2, 4], &(0..8).collect::<Vec<_>>())
            .unwrap()
            .is_none()
    );
}

#[test]
fn device_grid_handlers_use_source_axis_zero_length() {
    let grid = DeviceGrid::from_vec((0..8).collect::<Vec<_>>(), &[4, 2]).unwrap();
    let mesh = _v4i_v8i_create_device_mesh(&[8_usize], &grid)
        .unwrap()
        .unwrap();
    assert_eq!(mesh.shape(), &[8]);
    assert_eq!(mesh.to_vec().unwrap(), vec![0, 1, 2, 3, 6, 7, 4, 5]);

    let mesh = _tpu_v2_v3_create_device_mesh(&[8_usize], &grid).unwrap();
    assert_eq!(mesh.shape(), &[8]);
    assert_eq!(mesh.to_vec().unwrap(), vec![0, 1, 2, 3, 6, 7, 4, 5]);

    let grid = DeviceGrid::from_vec((0..16).collect::<Vec<_>>(), &[8, 2]).unwrap();
    let mesh = _tpu_v2_v3_create_device_mesh(&[8, 2], &grid).unwrap();
    assert_eq!(mesh.shape(), &[8, 2]);
    assert_eq!(
        mesh.to_vec().unwrap(),
        vec![0, 1, 2, 3, 4, 5, 6, 7, 12, 13, 14, 15, 8, 9, 10, 11]
    );
}

#[test]
fn invalid_shapes_fail_after_conversion_on_eight_device_branch() {
    let error = _tpu_v2_v3_create_device_mesh(&[3, 3], &(0..8).collect::<Vec<_>>()).unwrap_err();
    assert_eq!(error.class, SourceErrorClass::ValueError);
    assert!(error.message.contains("cannot reshape"));
}

#[test]
fn empty_shape_is_rejected_before_non_eight_conversion() {
    let error =
        _tpu_v2_v3_create_device_mesh(&[] as &[usize], &(0..3).collect::<Vec<_>>()).unwrap_err();
    assert_eq!(error.class, SourceErrorClass::IndexError);
    assert_eq!(error.message, "tuple index out of range");
}

struct ScalarConversionInput {
    length: usize,
}

impl DeviceInput<usize> for ScalarConversionInput {
    fn device_len(&self) -> Result<usize, SourceError> {
        Ok(self.length)
    }

    fn as_device_grid(&self) -> Result<DeviceGrid<usize>, SourceError> {
        DeviceGrid::from_vec(vec![0], &[])
    }
}

struct LateEmptyShape;

impl MeshShapeInput for LateEmptyShape {
    fn shape_len(&self) -> Result<usize, SourceError> {
        Ok(1)
    }

    fn shape_at(&self, index: usize) -> Result<BigInt, SourceError> {
        if index == 0 {
            Ok(BigInt::from(8_u8))
        } else {
            Err(SourceError::new(
                SourceErrorClass::IndexError,
                "shape index",
            ))
        }
    }

    fn shape_values(&self) -> Result<Vec<BigInt>, SourceError> {
        Ok(Vec::new())
    }
}

#[test]
fn eight_device_scalar_conversion_reports_numpy_rank_index_error() {
    let error = _tpu_v2_v3_create_device_mesh(&[8_usize], &ScalarConversionInput { length: 8 })
        .unwrap_err();
    assert_eq!(error.class, SourceErrorClass::IndexError);
    assert_eq!(
        error.message,
        "too many indices for array: array is 0-dimensional, but 1 were indexed"
    );
}

#[test]
fn non_eight_late_empty_shape_cannot_underflow_rank_dispatch() {
    let error =
        _tpu_v2_v3_create_device_mesh(&LateEmptyShape, &(0..1).collect::<Vec<_>>()).unwrap_err();
    assert_eq!(error.class, SourceErrorClass::IndexError);
    assert_eq!(
        error.message,
        "too many indices for array: array is 0-dimensional, but 1 were indexed"
    );
}
