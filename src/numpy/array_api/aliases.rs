use std::borrow::Borrow;
use crate::_src::core::{CoreIrError, CoreIrValue};
use crate::_src::dtypes::DType;
use crate::_src::numpy::{
    array_creation, einsum, indexing, lax_numpy as core, reductions, setops, sorting,
    window_functions,
};
use crate::Array;
use crate::array::or_panic;

pub fn try_sum_axis(
    a: impl Borrow<Array>,
    axis: Option<&[isize]>,
    keepdims: bool,
) -> Result<Array, CoreIrError> {
    Array::from_core(reductions::sum(&a.borrow().to_core()?, axis, keepdims)?)
}
/// Convenience wrapper over `reductions::sum` taking an explicit axis slice;
/// prefer [`sum`] when matching the canonical single-axis/all-axis signature.
pub fn sum_axis(a: impl Borrow<Array>, axis: Option<&[isize]>, keepdims: bool) -> Array {
    or_panic(try_sum_axis(a, axis, keepdims))
}
pub fn try_mean_axis(
    a: impl Borrow<Array>,
    axis: Option<&[isize]>,
    keepdims: bool,
) -> Result<Array, CoreIrError> {
    Array::from_core(reductions::mean(&a.borrow().to_core()?, axis, keepdims)?)
}
pub fn mean_axis(a: impl Borrow<Array>, axis: Option<&[isize]>, keepdims: bool) -> Array {
    or_panic(try_mean_axis(a, axis, keepdims))
}

pub fn try_concat(arrays: &[&Array], axis: isize) -> Result<Array, CoreIrError> {
    let vals = arrays
        .iter()
        .map(|a| a.to_core())
        .collect::<Result<Vec<_>, _>>()?;
    Array::from_core(core::concatenate(&vals, axis)?)
}
pub fn concat(arrays: &[&Array], axis: isize) -> Array {
    or_panic(try_concat(arrays, axis))
}
pub fn try_stack_arrays(arrays: &[&Array], axis: isize) -> Result<Array, CoreIrError> {
    let vals = arrays
        .iter()
        .map(|a| a.to_core())
        .collect::<Result<Vec<_>, _>>()?;
    Array::from_core(core::stack(&vals, axis)?)
}
/// Borrowed-slice wrapper over `core::stack` returning a concrete [`Array`].
pub fn stack_arrays(arrays: &[&Array], axis: isize) -> Array {
    or_panic(try_stack_arrays(arrays, axis))
}
pub fn try_eye_array(size: usize, dtype: DType) -> Result<Array, CoreIrError> {
    Array::from_core(core::eye(size, dtype)?)
}
pub fn eye_array(size: usize, dtype: DType) -> Array {
    or_panic(try_eye_array(size, dtype))
}
pub fn try_full_array(
    shape: &[usize],
    value: crate::_src::ndarray_host::NdArrayScalar,
) -> Result<Array, CoreIrError> {
    Array::from_core(array_creation::full(shape, value)?)
}
pub fn full_array(shape: &[usize], value: crate::_src::ndarray_host::NdArrayScalar) -> Array {
    or_panic(try_full_array(shape, value))
}

pub(super) fn arrays_to_cores(arrays: &[&Array]) -> Result<Vec<CoreIrValue>, CoreIrError> {
    arrays.iter().map(|a| a.to_core()).collect()
}

pub(super) fn cores_to_arrays(values: Vec<CoreIrValue>) -> Result<Vec<Array>, CoreIrError> {
    values.into_iter().map(Array::from_core).collect()
}

macro_rules! creation_alias {
    ($name:ident, $try_name:ident, $target:path, ($($arg:ident: $ty:ty),*)) => {
        pub fn $try_name($($arg: $ty),*) -> Result<Array, CoreIrError> {
            Array::from_core($target($($arg),*)?)
        }
        pub fn $name($($arg: $ty),*) -> Array {
            or_panic($try_name($($arg),*))
        }
    };
}

creation_alias!(empty_array, try_empty_array, array_creation::empty, (shape: &[usize], dtype: DType));
creation_alias!(logspace_array, try_logspace_array, array_creation::logspace, (start: f64, stop: f64, num: usize, base: f64, endpoint: bool, dtype: DType));
creation_alias!(geomspace_array, try_geomspace_array, array_creation::geomspace, (start: f64, stop: f64, num: usize, endpoint: bool, dtype: DType));
creation_alias!(identity_array, try_identity_array, array_creation::identity, (n: usize, dtype: DType));
creation_alias!(tri_array, try_tri_array, core::tri, (n: usize, m: Option<usize>, k: isize, dtype: DType));
creation_alias!(blackman_array, try_blackman_array, window_functions::blackman, (m: isize));
creation_alias!(bartlett_array, try_bartlett_array, window_functions::bartlett, (m: isize));
creation_alias!(hamming_array, try_hamming_array, window_functions::hamming, (m: isize));
creation_alias!(hanning_array, try_hanning_array, window_functions::hanning, (m: isize));
creation_alias!(kaiser_array, try_kaiser_array, window_functions::kaiser, (m: isize, beta: f64));
creation_alias!(indices_array, try_indices_array, core::indices, (dimensions: &[usize]));

pub fn try_diag_indices_arrays(n: usize, ndim: usize) -> Result<Vec<Array>, CoreIrError> {
    cores_to_arrays(core::diag_indices(n, ndim)?)
}
pub fn diag_indices_arrays(n: usize, ndim: usize) -> Vec<Array> {
    or_panic(try_diag_indices_arrays(n, ndim))
}

macro_rules! tuple2_creation_alias {
    ($($name:ident, $try_name:ident => $target:path),+ $(,)?) => {
        $(
            pub fn $try_name(
                n: usize,
                k: isize,
                m: Option<usize>,
            ) -> Result<(Array, Array), CoreIrError> {
                let (r, c) = $target(n, k, m)?;
                Ok((Array::from_core(r)?, Array::from_core(c)?))
            }
            pub fn $name(n: usize, k: isize, m: Option<usize>) -> (Array, Array) {
                or_panic($try_name(n, k, m))
            }
        )+
    };
}
tuple2_creation_alias!(
    triu_indices_array, try_triu_indices_array => core::triu_indices,
    tril_indices_array, try_tril_indices_array => core::tril_indices,
);

macro_rules! slice_to_array {
    ($($name:ident, $try_name:ident => $target:path),+ $(,)?) => {
        $(
            pub fn $try_name(arrays: &[&Array]) -> Result<Array, CoreIrError> {
                Array::from_core($target(&arrays_to_cores(arrays)?)?)
            }
            pub fn $name(arrays: &[&Array]) -> Array {
                or_panic($try_name(arrays))
            }
        )+
    };
}

slice_to_array!(
    vstack_arrays, try_vstack_arrays => core::vstack,
    hstack_arrays, try_hstack_arrays => core::hstack,
    dstack_arrays, try_dstack_arrays => core::dstack,
    column_stack_arrays, try_column_stack_arrays => core::column_stack,
);

macro_rules! split_helper {
    ($($name:ident, $try_name:ident($($arg:ident: $ty:ty),*) => $target:path),+ $(,)?) => {
        $(
            pub fn $try_name(ary: impl Borrow<Array>, $($arg: $ty),*) -> Result<Vec<Array>, CoreIrError> {
                cores_to_arrays($target(&ary.borrow().to_core()?, $($arg),*)?)
            }
            pub fn $name(ary: impl Borrow<Array>, $($arg: $ty),*) -> Vec<Array> {
                or_panic($try_name(ary, $($arg),*))
            }
        )+
    };
}

split_helper!(
    split_arrays, try_split_arrays(sections: usize, axis: isize) => core::split,
    array_split_arrays, try_array_split_arrays(sections: usize, axis: isize) => core::array_split,
    hsplit_arrays, try_hsplit_arrays(sections: usize) => core::hsplit,
    vsplit_arrays, try_vsplit_arrays(sections: usize) => core::vsplit,
    dsplit_arrays, try_dsplit_arrays(sections: usize) => core::dsplit,
    nonzero_arrays, try_nonzero_arrays(size: Option<usize>, fill_value: Option<i64>) => indexing::nonzero,
);

pub fn try_broadcast_arrays_vec(args: &[&Array]) -> Result<Vec<Array>, CoreIrError> {
    cores_to_arrays(core::broadcast_arrays(&arrays_to_cores(args)?)?)
}
pub fn broadcast_arrays_vec(args: &[&Array]) -> Vec<Array> {
    or_panic(try_broadcast_arrays_vec(args))
}

pub fn try_meshgrid_arrays(xi: &[&Array], indexing: &str) -> Result<Vec<Array>, CoreIrError> {
    cores_to_arrays(core::meshgrid(&arrays_to_cores(xi)?, indexing)?)
}
pub fn meshgrid_arrays(xi: &[&Array], indexing: &str) -> Vec<Array> {
    or_panic(try_meshgrid_arrays(xi, indexing))
}

pub fn try_choose_arrays(a: impl Borrow<Array>, choices: &[&Array]) -> Result<Array, CoreIrError> {
    Array::from_core(core::choose(
        &a.borrow().to_core()?,
        &arrays_to_cores(choices)?,
    )?)
}
pub fn choose_arrays(a: impl Borrow<Array>, choices: &[&Array]) -> Array {
    or_panic(try_choose_arrays(a, choices))
}

pub fn try_select_arrays(
    condlist: &[&Array],
    choicelist: &[&Array],
    default: impl Borrow<Array>,
) -> Result<Array, CoreIrError> {
    Array::from_core(core::select(
        &arrays_to_cores(condlist)?,
        &arrays_to_cores(choicelist)?,
        &default.borrow().to_core()?,
    )?)
}
pub fn select_arrays(
    condlist: &[&Array],
    choicelist: &[&Array],
    default: impl Borrow<Array>,
) -> Array {
    or_panic(try_select_arrays(condlist, choicelist, default))
}

pub fn try_lexsort_arrays(
    keys: &[&Array],
    axis: isize,
    batch_size: usize,
) -> Result<Array, CoreIrError> {
    Array::from_core(sorting::lexsort(&arrays_to_cores(keys)?, axis, batch_size)?)
}
pub fn lexsort_arrays(keys: &[&Array], axis: isize, batch_size: usize) -> Array {
    or_panic(try_lexsort_arrays(keys, axis, batch_size))
}

pub fn try_histogram_array(
    a: impl Borrow<Array>,
    bins: usize,
    range: Option<(f64, f64)>,
) -> Result<(Array, Array), CoreIrError> {
    let (hist, edges) = core::histogram(&a.borrow().to_core()?, bins, range)?;
    Ok((Array::from_core(hist)?, Array::from_core(edges)?))
}
/// Concrete-[`Array`] wrapper over `core::histogram`; prefer [`histogram`]
/// for generic [`NumpyOperand`] callers.
pub fn histogram_array(
    a: impl Borrow<Array>,
    bins: usize,
    range: Option<(f64, f64)>,
) -> (Array, Array) {
    or_panic(try_histogram_array(a, bins, range))
}

/// Array-facing result of [`unique_array`].
pub struct UniqueArrayResult {
    pub values: Array,
    pub indices: Option<Array>,
    pub inverse: Option<Array>,
    pub counts: Option<Array>,
}

#[allow(clippy::too_many_arguments)]
pub fn try_unique_array(
    ar: impl Borrow<Array>,
    return_index: bool,
    return_inverse: bool,
    return_counts: bool,
    axis: Option<isize>,
    equal_nan: bool,
    size: Option<usize>,
    fill_value: Option<&Array>,
) -> Result<UniqueArrayResult, CoreIrError> {
    let fill = fill_value.map(Array::to_core).transpose()?;
    let res = setops::unique(
        &ar.borrow().to_core()?,
        return_index,
        return_inverse,
        return_counts,
        axis,
        equal_nan,
        size,
        fill.as_ref(),
    )?;
    Ok(UniqueArrayResult {
        values: Array::from_core(res.values)?,
        indices: res.indices.map(Array::from_core).transpose()?,
        inverse: res.inverse.map(Array::from_core).transpose()?,
        counts: res.counts.map(Array::from_core).transpose()?,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn unique_array(
    ar: impl Borrow<Array>,
    return_index: bool,
    return_inverse: bool,
    return_counts: bool,
    axis: Option<isize>,
    equal_nan: bool,
    size: Option<usize>,
    fill_value: Option<&Array>,
) -> UniqueArrayResult {
    or_panic(try_unique_array(
        ar,
        return_index,
        return_inverse,
        return_counts,
        axis,
        equal_nan,
        size,
        fill_value,
    ))
}

pub fn try_einsum_arrays(subscripts: &str, operands: &[&Array]) -> Result<Array, CoreIrError> {
    let cores = arrays_to_cores(operands)?;
    Array::from_core(einsum::einsum_values(subscripts, &cores)?)
}

pub fn einsum_arrays(subscripts: &str, operands: &[&Array]) -> Array {
    or_panic(try_einsum_arrays(subscripts, operands))
}

