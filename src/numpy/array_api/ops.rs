use crate::_src::core::{CoreIrError, CoreIrValue};
use crate::_src::dtypes::DType;
use crate::_src::numpy::{
    array_creation, indexing, lax_numpy as core, reductions, setops, sorting,
    tensor_contractions, ufuncs,
};
use crate::Array;

use super::operands::{NumpyExtraOperand, NumpyOperand};

macro_rules! op_unary_borrowed {
    ($($name:ident => $module:ident),+ $(,)?) => {
        $(
            pub fn $name<A: NumpyOperand + ?Sized>(a: &A) -> A::Output {
                A::finish(a.core_value().and_then(|v| $module::$name(&v)))
            }
        )+
    };
}

macro_rules! op_with_args {
    ($($name:ident($($arg:ident: $ty:ty),*) => $module:ident),+ $(,)?) => {
        $(
            pub fn $name<A: NumpyOperand + ?Sized>(a: &A, $($arg: $ty),*) -> A::Output {
                A::finish(a.core_value().and_then(|v| $module::$name(&v, $($arg),*)))
            }
        )+
    };
}

op_unary_borrowed!(
    ravel => core,
    atleast_1d => core,
    atleast_2d => core,
    atleast_3d => core,
    trace => core,
    flipud => core,
    fliplr => core,
    matrix_transpose => core,
    trunc => core,
    fix => core,
    corrcoef => core,
    signbit => core,
    sinc => core,
    iscomplex => core,
    isreal => core,
    ediff1d => core,
    flatnonzero => core,
    spacing => core,
    argwhere => indexing,
    median => reductions,
    nanmedian => reductions,
    positive => ufuncs,
    deg2rad => ufuncs,
    radians => ufuncs,
    rad2deg => ufuncs,
    degrees => ufuncs,
    absolute => ufuncs,
    fabs => ufuncs,
    isposinf => ufuncs,
    isneginf => ufuncs,
    bitwise_not => ufuncs,
    bitwise_invert => ufuncs,
    real => ufuncs,
    imag => ufuncs,
    conj => ufuncs,
    conjugate => ufuncs,
);

macro_rules! op_binary_borrowed {
    ($($name:ident => $module:ident),+ $(,)?) => {
        $(
            pub fn $name<A: NumpyOperand + ?Sized, B: NumpyOperand + ?Sized>(
                a: &A,
                b: &B,
            ) -> A::Output {
                A::finish((|| $module::$name(&a.core_value()?, &b.core_value()?))())
            }
        )+
    };
}

op_binary_borrowed!(
    union1d => setops,
    intersect1d => setops,
    setdiff1d => setops,
    setxor1d => setops,
    true_divide => ufuncs,
    ldexp => ufuncs,
    float_power => ufuncs,
    kron => tensor_contractions,
    vecdot => tensor_contractions,
    heaviside => core,
    copysign => core,
    cross => core,
    extract => core,
    nextafter => core,
);

macro_rules! op_binary_with_args {
    ($($name:ident($($arg:ident: $ty:ty),+) => $module:ident),+ $(,)?) => {
        $(
            pub fn $name<A: NumpyOperand + ?Sized, B: NumpyOperand + ?Sized>(
                a: &A,
                b: &B,
                $($arg: $ty),+
            ) -> A::Output {
                A::finish((|| $module::$name(&a.core_value()?, &b.core_value()?, $($arg),+))())
            }
        )+
    };
}

op_binary_with_args!(
    append(axis: Option<isize>) => core,
    isclose(rtol: f32, atol: f32) => core,
    allclose(rtol: f32, atol: f32) => core,
    digitize(right: bool) => core,
    convolve(mode: &str) => core,
    correlate(mode: &str) => core,
    compress(axis: Option<isize>) => core,
);

macro_rules! op_tuple2 {
    ($($name:ident($($arg:ident: $ty:ty),*) => $module:ident),+ $(,)?) => {
        $(
            pub fn $name<A: NumpyExtraOperand + ?Sized>(a: &A, $($arg: $ty),*) -> A::Tuple2Output {
                A::finish_tuple2(a.core_value().and_then(|v| $module::$name(&v, $($arg),*)))
            }
        )+
    };
}

op_tuple2!(
    modf() => core,
    frexp() => core,
    triu_indices_from(k: isize) => core,
    tril_indices_from(k: isize) => core,
);

pub fn divmod<A: NumpyExtraOperand + ?Sized, B: NumpyOperand + ?Sized>(
    x: &A,
    y: &B,
) -> A::Tuple2Output {
    A::finish_tuple2((|| ufuncs::divmod(&x.core_value()?, &y.core_value()?))())
}

macro_rules! op_vec {
    ($($name:ident($($arg:ident: $ty:ty),*) => $module:ident),+ $(,)?) => {
        $(
            pub fn $name<A: NumpyExtraOperand + ?Sized>(a: &A, $($arg: $ty),*) -> A::VecOutput {
                A::finish_vec(a.core_value().and_then(|v| $module::$name(&v, $($arg),*)))
            }
        )+
    };
}

op_vec!(
    unstack(axis: isize) => core,
    unravel_index(shape: &[usize]) => core,
    diag_indices_from() => core,
);

macro_rules! op_scalar {
    ($($name:ident($($arg:ident: $ty:ty),*) -> $ret:ty => $module:ident),+ $(,)?) => {
        $(
            pub fn $name<A: NumpyExtraOperand + ?Sized>(
                a: &A,
                $($arg: $ty),*
            ) -> A::ScalarOutput<$ret> {
                A::finish_scalar(a.core_value().and_then(|v| $module::$name(&v, $($arg),*)))
            }
        )+
    };
}

op_scalar!(
    ndim() -> usize => core,
    shape() -> Vec<usize> => core,
    size(axis: Option<isize>) -> usize => core,
    nanargmax() -> isize => core,
    nanargmin() -> isize => core,
    isscalar() -> bool => core,
);

fn operands_to_cores<A: NumpyOperand>(arrays: &[A]) -> Result<Vec<CoreIrValue>, CoreIrError> {
    arrays.iter().map(NumpyOperand::core_value).collect()
}

pub fn concatenate<A: NumpyOperand>(arrays: &[A], axis: isize) -> A::Output {
    A::finish(operands_to_cores(arrays).and_then(|v| core::concatenate(&v, axis)))
}

pub fn row_stack<A: NumpyOperand>(arrays: &[A]) -> A::Output {
    A::finish(operands_to_cores(arrays).and_then(|v| core::row_stack(&v)))
}

pub fn ravel_multi_index<A: NumpyOperand>(multi_index: &[A], dims: &[usize]) -> A::Output {
    A::finish(operands_to_cores(multi_index).and_then(|v| core::ravel_multi_index(&v, dims)))
}

pub fn ix_<A: NumpyExtraOperand>(args: &[A]) -> A::VecOutput {
    A::finish_vec(operands_to_cores(args).and_then(|v| core::ix_(&v)))
}

pub fn put<A: NumpyOperand + ?Sized, V: NumpyOperand + ?Sized>(
    a: &A,
    ind: &[isize],
    v: &V,
    mode: &str,
) -> A::Output {
    A::finish((|| indexing::put(&a.core_value()?, ind, &v.core_value()?, mode))())
}

pub fn place<A: NumpyOperand + ?Sized, M: NumpyOperand + ?Sized, V: NumpyOperand + ?Sized>(
    arr: &A,
    mask: &M,
    vals: &V,
) -> A::Output {
    A::finish((|| indexing::place(&arr.core_value()?, &mask.core_value()?, &vals.core_value()?))())
}

pub fn put_along_axis<
    A: NumpyOperand + ?Sized,
    I: NumpyOperand + ?Sized,
    V: NumpyOperand + ?Sized,
>(
    arr: &A,
    indices: &I,
    values: &V,
    axis: isize,
) -> A::Output {
    A::finish((|| {
        indexing::put_along_axis(
            &arr.core_value()?,
            &indices.core_value()?,
            &values.core_value()?,
            axis,
        )
    })())
}

pub fn insert<A: NumpyOperand + ?Sized, V: NumpyOperand + ?Sized>(
    arr: &A,
    index: usize,
    values: &V,
) -> A::Output {
    A::finish((|| core::insert(&arr.core_value()?, index, &values.core_value()?))())
}

pub fn trapezoid<A: NumpyOperand + ?Sized>(y: &A, x: Option<&A>, dx: f32) -> A::Output {
    A::finish((|| {
        let xv = x.map(NumpyOperand::core_value).transpose()?;
        core::trapezoid(&y.core_value()?, xv.as_ref(), dx)
    })())
}

/// Index dtype Python uses when the caller does not name one: `dtypes.int_`
/// (int32 with x64 off, int64 with x64 on).
fn default_index_dtype() -> DType {
    crate::_src::dtypes::default_int_dtype(&crate::_src::abstract_arrays::dtype_config())
}

pub fn argmax<A: NumpyOperand + ?Sized>(
    a: &A,
    axis: Option<isize>,
    index_dtype: Option<DType>,
) -> A::Output {
    A::finish(a.core_value().and_then(|v| {
        core::argmax(&v, axis, index_dtype.unwrap_or_else(default_index_dtype))
    }))
}

pub fn argmin<A: NumpyOperand + ?Sized>(
    a: &A,
    axis: Option<isize>,
    index_dtype: Option<DType>,
) -> A::Output {
    A::finish(a.core_value().and_then(|v| {
        core::argmin(&v, axis, index_dtype.unwrap_or_else(default_index_dtype))
    }))
}

op_with_args!(
    squeeze(axis: Option<&[isize]>) => core,
    expand_dims(axis: isize) => core,
    broadcast_to(shape: &[usize]) => core,
    astype(dtype: DType) => core,
    swapaxes(axis1: isize, axis2: isize) => core,
    tile(reps: &[usize]) => core,
    triu(k: isize) => core,
    tril(k: isize) => core,
    diag(k: isize) => core,
    diagflat(k: isize) => core,
    round(decimals: i32) => core,
    around(decimals: i32) => core,
    angle(deg: bool) => core,
    rot90(k: isize, axes: (isize, isize)) => core,
    unwrap(discont: Option<f64>, period: f64) => core,
    trim_zeros(trim: &str) => core,
    histogram_bin_edges(bins: usize, range: Option<(f64, f64)>) => core,
    vander(n: Option<usize>, increasing: bool) => core,
    packbits(bitorder: &str) => core,
    unpackbits(bitorder: &str) => core,
    delete(indices: &[isize]) => core,
    gradient(spacing: f64) => core,
    resize(new_shape: &[usize]) => core,
    moveaxis(source: isize, destination: isize) => core,
    rollaxis(axis: isize, start: isize) => core,
    repeat(repeats: usize, axis: Option<isize>) => core,
    cov(ddof: f64) => core,
    roll(shifts: &[isize], axes: Option<&[isize]>) => indexing,
    flip(axes: Option<&[isize]>) => indexing,
    take(indices: &[i64], axis: Option<isize>) => indexing,
    zeros_like(dtype: Option<DType>) => array_creation,
    ones_like(dtype: Option<DType>) => array_creation,
    empty_like(dtype: Option<DType>) => array_creation,
    nan_to_num(nan: f32, posinf: f32, neginf: f32) => ufuncs,
    prod(axis: Option<&[isize]>, keepdims: bool) => reductions,
    max(axis: Option<&[isize]>, keepdims: bool) => reductions,
    min(axis: Option<&[isize]>, keepdims: bool) => reductions,
    any(axis: Option<&[isize]>, keepdims: bool) => reductions,
    all(axis: Option<&[isize]>, keepdims: bool) => reductions,
    var(axis: Option<&[isize]>, ddof: f64, keepdims: bool) => reductions,
    std(axis: Option<&[isize]>, ddof: f64, keepdims: bool) => reductions,
    ptp(axis: Option<&[isize]>, keepdims: bool) => reductions,
    nansum(axis: Option<&[isize]>, keepdims: bool) => reductions,
    nanprod(axis: Option<&[isize]>, keepdims: bool) => reductions,
    nanmin(axis: Option<&[isize]>, keepdims: bool) => reductions,
    nanmax(axis: Option<&[isize]>, keepdims: bool) => reductions,
    nanmean(axis: Option<&[isize]>, keepdims: bool) => reductions,
    nanvar(axis: Option<&[isize]>, ddof: f64, keepdims: bool) => reductions,
    nanstd(axis: Option<&[isize]>, ddof: f64, keepdims: bool) => reductions,
    quantile(q: f64, skip_nan: bool) => reductions,
    percentile(q: f64, skip_nan: bool) => reductions,
    cumsum(axis: Option<isize>, dtype: Option<DType>) => reductions,
    cumprod(axis: Option<isize>, dtype: Option<DType>) => reductions,
    nancumsum(axis: Option<isize>) => reductions,
    nancumprod(axis: Option<isize>) => reductions,
    count_nonzero(axis: Option<&[isize]>, keepdims: bool) => reductions,
    sort(axis: Option<isize>, stable: bool, descending: bool) => sorting,
    argsort(axis: Option<isize>, stable: bool, descending: bool) => sorting,
    partition(kth: isize, axis: isize) => sorting,
    argpartition(kth: isize, axis: isize) => sorting,
);

pub fn full_like<A: NumpyOperand + ?Sized>(
    a: &A,
    fill_value: impl core::IntoArray,
) -> A::Output {
    A::finish(a.core_value().and_then(|v| array_creation::full_like(&v, fill_value)))
}

pub fn diff<A: NumpyOperand + ?Sized>(
    a: &A,
    n: usize,
    axis: isize,
    prepend: Option<&A>,
    append: Option<&A>,
) -> A::Output {
    A::finish((|| {
        let av = a.core_value()?;
        let pre = prepend.map(NumpyOperand::core_value).transpose()?;
        let app = append.map(NumpyOperand::core_value).transpose()?;
        indexing::diff(&av, n, axis, pre.as_ref(), app.as_ref())
    })())
}

pub fn interp<A: NumpyOperand + ?Sized, B: NumpyOperand + ?Sized, C: NumpyOperand + ?Sized>(
    x: &A,
    xp: &B,
    fp: &C,
    left: Option<f64>,
    right: Option<f64>,
) -> A::Output {
    A::finish((|| {
        core::interp(
            &x.core_value()?,
            &xp.core_value()?,
            &fp.core_value()?,
            left,
            right,
        )
    })())
}

pub fn pad<A: NumpyOperand + ?Sized, B: NumpyOperand + ?Sized>(
    x: &A,
    pad_width: &[(isize, isize)],
    constant_value: &B,
) -> A::Output {
    A::finish((|| core::pad(&x.core_value()?, pad_width, &constant_value.core_value()?))())
}

pub fn take_along_axis<A: NumpyOperand + ?Sized, B: NumpyOperand + ?Sized>(
    arr: &A,
    indices: &B,
    axis: Option<isize>,
    wrap_negative: bool,
    mode: &str,
    fill_value: Option<&A>,
) -> A::Output {
    A::finish((|| {
        let fill = fill_value.map(NumpyOperand::core_value).transpose()?;
        indexing::take_along_axis(
            &arr.core_value()?,
            &indices.core_value()?,
            axis,
            wrap_negative,
            mode,
            fill.as_ref(),
        )
    })())
}

pub fn bincount<A: NumpyOperand + ?Sized>(
    x: &A,
    weights: Option<&A>,
    minlength: usize,
) -> A::Output {
    A::finish((|| {
        let w = weights.map(NumpyOperand::core_value).transpose()?;
        core::bincount(&x.core_value()?, w.as_ref(), minlength)
    })())
}

pub fn average<A: NumpyOperand + ?Sized>(
    a: &A,
    axis: Option<&[isize]>,
    weights: Option<&A>,
    keepdims: bool,
) -> A::Output {
    A::finish((|| {
        let w = weights.map(NumpyOperand::core_value).transpose()?;
        core::average(&a.core_value()?, axis, w.as_ref(), keepdims)
    })())
}

pub fn searchsorted<A: NumpyOperand + ?Sized, B: NumpyOperand + ?Sized>(
    a: &A,
    v: &B,
    side: &str,
    sorter: Option<&A>,
) -> A::Output {
    A::finish((|| {
        let s = sorter.map(NumpyOperand::core_value).transpose()?;
        sorting::searchsorted(&a.core_value()?, &v.core_value()?, side, s.as_ref())
    })())
}

pub fn tensordot<A: NumpyOperand + ?Sized, B: NumpyOperand + ?Sized>(
    a: &A,
    b: &B,
    axes_a: &[usize],
    axes_b: &[usize],
) -> A::Output {
    A::finish((|| {
        let av = a.core_value()?;
        let bv = b.core_value()?;
        if A::PUBLIC {
            let a = Array::from_core(av)?;
            let b = Array::from_core(bv)?;
            let dtype = a.binary_dtype(&b)?;
            tensor_contractions::tensordot(
                &a.cast(dtype)?.to_core()?,
                &b.cast(dtype)?.to_core()?,
                axes_a,
                axes_b,
            )
        } else {
            tensor_contractions::tensordot(&av, &bv, axes_a, axes_b)
        }
    })())
}

pub fn isin<A: NumpyOperand + ?Sized, B: NumpyOperand + ?Sized>(
    element: &A,
    test_elements: &B,
    invert: bool,
) -> A::Output {
    A::finish((|| setops::isin(&element.core_value()?, &test_elements.core_value()?, invert))())
}

pub fn clip<A: NumpyOperand + ?Sized>(
    x: &A,
    min: Option<&A>,
    max: Option<&A>,
) -> A::Output {
    A::finish((|| {
        let xv = x.core_value()?;
        let min_v = min.map(NumpyOperand::core_value).transpose()?;
        let max_v = max.map(NumpyOperand::core_value).transpose()?;
        core::clip(&xv, min_v.as_ref(), max_v.as_ref())
    })())
}

