//! Front-end contract for `jax._src.third_party.scipy.interpolate`.

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

/// Converts coordinate columns into the `(..., ndim)` rows consumed by the
/// interpolator. This is the tuple form of the source helper.
pub fn _ndim_coords_from_arrays(columns: &[Vec<f64>]) -> Result<Vec<Vec<f64>>, CoreIrError> {
    let Some(first) = columns.first() else {
        return Ok(Vec::new());
    };
    if columns.iter().any(|column| column.len() != first.len()) {
        return Err(value_error("coordinate arrays do not have the same shape"));
    }
    Ok((0..first.len())
        .map(|row| columns.iter().map(|column| column[row]).collect())
        .collect())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum InterpolationMethod {
    Linear,
    Nearest,
}

impl InterpolationMethod {
    fn parse(method: &str) -> Result<Self, CoreIrError> {
        match method {
            "linear" => Ok(Self::Linear),
            "nearest" => Ok(Self::Nearest),
            _ => Err(value_error(format!("method '{method}' is not defined"))),
        }
    }
}

/// Host-side equivalent of JAX's regular-grid interpolation object.
///
/// `values` is row-major and `values_shape` includes the grid axes followed by
/// any trailing value axes. The native boundary can replace this storage with
/// a device descriptor without changing validation or interpolation contracts.
#[derive(Clone, Debug)]
pub struct RegularGridInterpolator {
    pub grid: Vec<Vec<f64>>,
    values: Vec<f64>,
    values_shape: Vec<usize>,
    method: InterpolationMethod,
    fill_value: Option<f64>,
}

impl RegularGridInterpolator {
    /// Constructs the source object with its default `fill_value=np.nan`.
    pub fn new_default(
        points: Vec<Vec<f64>>,
        values: &[f64],
        values_shape: &[usize],
        method: &str,
        bounds_error: bool,
    ) -> Result<Self, CoreIrError> {
        Self::new(
            points,
            values,
            values_shape,
            method,
            bounds_error,
            Some(f64::NAN),
        )
    }

    /// Constructs the source object with its Python-visible validation order.
    pub fn new(
        points: Vec<Vec<f64>>,
        values: &[f64],
        values_shape: &[usize],
        method: &str,
        bounds_error: bool,
        fill_value: Option<f64>,
    ) -> Result<Self, CoreIrError> {
        let method = InterpolationMethod::parse(method)?;
        if bounds_error {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::NotImplementedError,
                "`bounds_error` takes no effect under JIT",
            )));
        }
        if points.len() > values_shape.len() {
            return Err(value_error(format!(
                "there are {} point arrays, but values has {} dimensions",
                points.len(),
                values_shape.len()
            )));
        }
        if points.iter().any(|point| point.len() < 2) {
            return Err(value_error(
                "each point array must contain at least two values",
            ));
        }
        if points
            .iter()
            .any(|point| point.windows(2).any(|pair| pair[0] >= pair[1]))
        {
            return Err(value_error("point arrays must be strictly increasing"));
        }
        if points
            .iter()
            .zip(values_shape)
            .any(|(point, &dimension)| point.len() != dimension)
        {
            return Err(value_error(
                "point arrays and values shape are incompatible",
            ));
        }
        let expected = values_shape
            .iter()
            .try_fold(1usize, |size, &dim| size.checked_mul(dim))
            .ok_or_else(|| value_error("values shape is too large"))?;
        if expected != values.len() {
            return Err(value_error(
                "values buffer length does not match values shape",
            ));
        }
        Ok(Self {
            grid: points,
            values: values.to_vec(),
            values_shape: values_shape.to_vec(),
            method,
            fill_value,
        })
    }

    pub fn method(&self) -> &'static str {
        match self.method {
            InterpolationMethod::Linear => "linear",
            InterpolationMethod::Nearest => "nearest",
        }
    }

    pub fn output_shape(&self, query_count: usize) -> Vec<usize> {
        let mut shape = vec![query_count];
        shape.extend_from_slice(&self.values_shape[self.grid.len()..]);
        shape
    }

    /// Evaluates rows of query coordinates and returns row-major output data.
    pub fn call(&self, xi: &[Vec<f64>], method: Option<&str>) -> Result<Vec<f64>, CoreIrError> {
        let method = match method {
            Some(method) => InterpolationMethod::parse(method)?,
            None => self.method,
        };
        let ndim = self.grid.len();
        if xi.iter().any(|row| row.len() != ndim) {
            let actual = xi.first().map_or(0, Vec::len);
            return Err(value_error(format!(
                "the requested sample points xi have dimension {actual}, but this RegularGridInterpolator has dimension {ndim}"
            )));
        }
        let trailing_size = self.values_shape[ndim..].iter().product::<usize>().max(1);
        let mut result = Vec::with_capacity(xi.len() * trailing_size);
        for row in xi {
            let mut lower = Vec::with_capacity(ndim);
            let mut distances = Vec::with_capacity(ndim);
            let mut out_of_bounds = false;
            for (x, grid) in row.iter().zip(&self.grid) {
                let index = grid.partition_point(|value| value < x);
                let i = index.saturating_sub(1).min(grid.len() - 2);
                let distance = (x - grid[i]) / (grid[i + 1] - grid[i]);
                out_of_bounds |= *x < grid[0] || *x > grid[grid.len() - 1];
                lower.push(i);
                distances.push(distance);
            }
            if out_of_bounds {
                if let Some(fill) = self.fill_value {
                    result.extend(std::iter::repeat_n(fill, trailing_size));
                    continue;
                }
            }
            let mut output = vec![0.0; trailing_size];
            match method {
                InterpolationMethod::Nearest => {
                    let indices: Vec<usize> = lower
                        .iter()
                        .zip(&distances)
                        .map(|(&i, &distance)| i + usize::from(distance > 0.5))
                        .collect();
                    let offset = self.grid_offset(&indices);
                    output.copy_from_slice(&self.values[offset..offset + trailing_size]);
                }
                InterpolationMethod::Linear => {
                    for mask in 0..(1usize << ndim) {
                        let mut indices = Vec::with_capacity(ndim);
                        let mut weight = 1.0;
                        for axis in 0..ndim {
                            let upper = (mask >> axis) & 1 == 1;
                            indices.push(lower[axis] + usize::from(upper));
                            weight *= if upper {
                                distances[axis]
                            } else {
                                1.0 - distances[axis]
                            };
                        }
                        let offset = self.grid_offset(&indices);
                        for (out, value) in output
                            .iter_mut()
                            .zip(&self.values[offset..offset + trailing_size])
                        {
                            *out += weight * value;
                        }
                    }
                }
            }
            result.extend(output);
        }
        Ok(result)
    }

    fn grid_offset(&self, indices: &[usize]) -> usize {
        let mut offset = 0;
        let mut stride = self.values_shape[self.grid.len()..]
            .iter()
            .product::<usize>()
            .max(1);
        for (axis, &index) in indices.iter().enumerate().rev() {
            offset += index * stride;
            stride *= self.grid[axis].len();
        }
        offset
    }
}

pub use crate::scipy::interpolate::*;
