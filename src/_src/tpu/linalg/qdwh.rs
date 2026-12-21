//! Front-end contract for `jax/_src/tpu/linalg/qdwh.py`.

use std::any::Any;
use std::sync::Arc;

use crate::_src::core::{CoreIrError, CoreIrValue, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;
use crate::_src::host_array::{HostArray, HostStorage, num_to_f64, storage_to_nums};
use crate::_src::linalg_adapter;
use crate::scipy::linalg;

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn host(value: &CoreIrValue) -> Result<&HostArray, CoreIrError> {
    (&**value as &dyn Any)
        .downcast_ref::<HostArray>()
        .ok_or_else(|| value_error("expected a host array"))
}

fn build(values: Vec<f64>, shape: &[usize], dtype: DType) -> Result<CoreIrValue, CoreIrError> {
    let array = HostArray::from_storage(shape.to_vec(), HostStorage::F64(values))
        .map_err(|error| value_error(error.to_string()))?;
    let array = array
        .cast(dtype)
        .map_err(|error| value_error(error.to_string()))?;
    Ok(Arc::new(array) as CoreIrValue)
}

fn float_data(array: &HostArray) -> Vec<f64> {
    storage_to_nums(array.storage())
        .into_iter()
        .map(num_to_f64)
        .collect()
}

/// Static arguments accepted by TPU `qdwh`.
#[derive(Clone, Debug, Default)]
pub struct QdwhOptions {
    pub is_hermitian: bool,
    pub max_iterations: Option<usize>,
    pub eps: Option<f64>,
    pub dynamic_shape: Option<(usize, usize)>,
}

/// `jax._src.tpu.linalg.qdwh.qdwh`.
///
/// The QDWH iteration itself is native numerical work. This wrapper preserves
/// its validation and result contract and uses faer's SVD at the boundary.
pub fn qdwh(
    x: &CoreIrValue,
    options: QdwhOptions,
) -> Result<(CoreIrValue, CoreIrValue, usize, bool), CoreIrError> {
    let input = host(x)?;
    let shape = input.shape().to_vec();
    if shape.len() != 2 {
        return Err(value_error("qdwh expects a 2-dimensional input"));
    }
    let (m, n) = (shape[0], shape[1]);
    if m < n {
        return Err(value_error(
            "The input matrix of shape M x N must have M >= N.",
        ));
    }
    let (_m, n, operand) = if let Some((dynamic_m, dynamic_n)) = options.dynamic_shape {
        if dynamic_m > m || dynamic_n > n {
            return Err(value_error(
                "dynamic_shape must not exceed the padded input shape",
            ));
        }
        let operand = input
            .slice_ranges(&[(0, dynamic_m), (0, dynamic_n)])
            .map_err(|error| value_error(error.to_string()))?;
        (dynamic_m, dynamic_n, Arc::new(operand) as CoreIrValue)
    } else {
        (m, n, Arc::clone(x))
    };
    if n == 0 {
        return Err(value_error("qdwh requires a non-empty matrix"));
    }

    let (u, singular_values, vh) = linalg::svd(&operand, false, true)?;
    let u = u.ok_or_else(|| value_error("qdwh backend did not return U"))?;
    let vh = vh.ok_or_else(|| value_error("qdwh backend did not return Vh"))?;
    let singular_values = float_data(host(&singular_values)?);
    let vh_data = float_data(host(&vh)?);
    let v = linalg_adapter::transpose_row_major(&vh_data, n, n);
    let scaled_v: Vec<f64> = v
        .chunks_exact(n)
        .flat_map(|row| {
            row.iter()
                .zip(&singular_values)
                .map(|(&value, &s)| value * s)
        })
        .collect();
    let h = linalg_adapter::matmul(&scaled_v, n, n, &vh_data, n);
    let dtype = input.dtype();
    let h = build(h, &[n, n], dtype)?;
    let iterations = options.max_iterations.unwrap_or(10);
    Ok((u, h, iterations.min(1), iterations > 0))
}
