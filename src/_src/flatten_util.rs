//! Port of `jax/_src/flatten_util.py` (`ravel_list` / `unravel_list` over `HostArray`).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;
use crate::_src::host_array::{HostArray, nums_to_storage, numpy_result_type, storage_to_nums};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn type_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::TypeError, message))
}

/// Captured structure enabling [`UnravelList::unravel`] to reconstruct a list
/// of [`HostArray`] leaves from a flat 1-D vector.
#[derive(Clone, Debug)]
pub struct UnravelList {
    sizes: Vec<usize>,
    shapes: Vec<Vec<usize>>,
    from_dtypes: Option<Vec<DType>>,
    to_dtype: Option<DType>,
}

impl UnravelList {
    /// Reconstruct the original leaf list from a flat 1-D [`HostArray`].
    pub fn unravel(&self, flat: &HostArray) -> Result<Vec<HostArray>, CoreIrError> {
        if self.sizes.is_empty() {
            return Ok(Vec::new());
        }
        if let Some(expected_dtype) = self.to_dtype
            && flat.dtype() != expected_dtype
        {
            return Err(type_error(format!(
                "unravel function given array of dtype {:?}, but expected dtype {:?}",
                flat.dtype(),
                expected_dtype
            )));
        }
        let expected_len: usize = self.sizes.iter().sum();
        let nums = storage_to_nums(flat.storage());
        if nums.len() != expected_len {
            return Err(value_error(format!(
                "unravel expected {expected_len} elements, got {}",
                nums.len()
            )));
        }
        let mut out = Vec::with_capacity(self.sizes.len());
        let mut offset = 0usize;
        for (i, (&size, shape)) in self.sizes.iter().zip(self.shapes.iter()).enumerate() {
            let chunk = &nums[offset..offset + size];
            offset += size;
            let dtype = match &self.from_dtypes {
                Some(dts) => dts[i],
                None => flat.dtype(),
            };
            let storage = nums_to_storage(chunk, dtype);
            out.push(
                HostArray::from_storage(shape.clone(), storage)
                    .map_err(|e| value_error(e.to_string()))?,
            );
        }
        Ok(out)
    }
}

/// Flatten a slice of [`HostArray`] leaves into a single 1-D [`HostArray`]
/// (promoting dtypes if needed) and return the matching [`UnravelList`] handle.
///
/// Mirrors `jax._src.flatten_util._ravel_list`, returning an empty `float32`
/// vector when `leaves` is empty.
pub fn ravel_list(leaves: &[HostArray]) -> Result<(HostArray, UnravelList), CoreIrError> {
    if leaves.is_empty() {
        let empty = HostArray::from_storage(vec![0], nums_to_storage(&[], DType::Float32))
            .map_err(|e| value_error(e.to_string()))?;
        return Ok((
            empty,
            UnravelList {
                sizes: Vec::new(),
                shapes: Vec::new(),
                from_dtypes: None,
                to_dtype: None,
            },
        ));
    }

    let from_dtypes: Vec<DType> = leaves.iter().map(HostArray::dtype).collect();
    let to_dtype = numpy_result_type(&from_dtypes).map_err(|e| value_error(e.to_string()))?;
    let all_same = from_dtypes.iter().all(|&dt| dt == to_dtype);

    let mut sizes = Vec::with_capacity(leaves.len());
    let mut shapes = Vec::with_capacity(leaves.len());
    let mut flat_nums = Vec::new();
    for leaf in leaves {
        let shape = leaf.shape().to_vec();
        let size: usize = shape.iter().product();
        sizes.push(size);
        shapes.push(shape);
        flat_nums.extend(storage_to_nums(leaf.storage()));
    }

    let flat = HostArray::from_storage(vec![flat_nums.len()], nums_to_storage(&flat_nums, to_dtype))
        .map_err(|e| value_error(e.to_string()))?;
    let unravel = if all_same {
        UnravelList {
            sizes,
            shapes,
            from_dtypes: None,
            to_dtype: None,
        }
    } else {
        UnravelList {
            sizes,
            shapes,
            from_dtypes: Some(from_dtypes),
            to_dtype: Some(to_dtype),
        }
    };
    Ok((flat, unravel))
}
