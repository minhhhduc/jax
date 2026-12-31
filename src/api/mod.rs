//! Public callable adapters over the existing tracing, AD, batching and PJRT APIs.

use crate::_src::core::{runtime_error};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::marker::PhantomData;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use jaxlib::pjrt_client::{PjrtClient, PjrtDevice};
use jaxlib::pjrt_executable::PjrtLoadedExecutable;
use ndarray::ArrayD;

use crate::_src::api::{self as core, DevicePutInput, JaxCallable};
use crate::_src::array::PjrtElement;
use crate::_src::core::{
    CoreIrError, CoreIrValue, Jaxpr, ShapedArray, SourceError, SourceErrorClass,
};
use crate::_src::dtypes::DType;
use crate::_src::numpy::lax_numpy;
use crate::Array;
use crate::array::or_panic;

/// Concrete array reference accepted by [`device_get`] and [`block_until_ready`].
pub trait DeviceArrayRef {
    fn as_native_array(&self) -> Result<&crate::_src::array::Array, CoreIrError>;
}

impl DeviceArrayRef for Array {
    fn as_native_array(&self) -> Result<&crate::_src::array::Array, CoreIrError> {
        self.native()
    }
}

impl DeviceArrayRef for crate::_src::array::Array {
    fn as_native_array(&self) -> Result<&crate::_src::array::Array, CoreIrError> {
        Ok(self)
    }
}

/// Transfer a host [`ndarray::ArrayViewD`] or device array onto `device`,
/// returning a device-backed [`Array`], inside an explicit `device_put`
/// transfer-guard scope.
pub fn device_put(
    client: &PjrtClient,
    device: &PjrtDevice,
    input: impl DevicePutInput,
) -> Result<Array, CoreIrError> {
    core::device_put(client, device, input).map(Array::from_native)
}

/// Transfer a host [`ndarray::ArrayViewD`] or device array onto the active
/// [`default_device`] (or device 0 of [`core::default_cpu_backend`]), returning
/// a device-backed [`Array`].
pub fn device_put_default(input: impl DevicePutInput) -> Result<Array, CoreIrError> {
    core::device_put_default(input).map(Array::from_native)
}

/// Copy a [`jax::Array`](Array) or native [`_src::array::Array`](crate::_src::array::Array)
/// back to host storage as an [`ArrayD`] of `T` inside an explicit
/// `device_get` transfer-guard scope.
pub fn device_get<T: PjrtElement>(
    array: &dyn DeviceArrayRef,
) -> Result<ArrayD<T>, CoreIrError> {
    core::device_get::<T>(array.as_native_array()?)
}

/// Block until a [`jax::Array`](Array) or native
/// [`_src::array::Array`](crate::_src::array::Array)'s ready event completes.
pub fn block_until_ready(array: &dyn DeviceArrayRef) -> Result<(), CoreIrError> {
    core::block_until_ready(array.as_native_array()?)
}

/// Input shape/dtype specification accepted by [`eval_shape_array`] and [`make_jaxpr_array`].
pub trait IntoShapedAval {
    fn to_shaped_array(&self) -> ShapedArray;
}

impl IntoShapedAval for ShapedArray {
    fn to_shaped_array(&self) -> ShapedArray {
        self.clone()
    }
}

impl IntoShapedAval for Array {
    fn to_shaped_array(&self) -> ShapedArray {
        self.shaped_array()
    }
}

impl<T: IntoShapedAval + ?Sized> IntoShapedAval for &T {
    fn to_shaped_array(&self) -> ShapedArray {
        (**self).to_shaped_array()
    }
}

static CACHE_GENERATION: AtomicU64 = AtomicU64::new(0);

/// Clear executable caches belonging to both public and legacy transforms.
pub fn clear_caches() {
    CACHE_GENERATION.fetch_add(1, Ordering::AcqRel);
    core::clear_caches();
}

thread_local! {
    static DISABLE_JIT_DEPTH: Cell<usize> = const { Cell::new(0) };
    static DEFAULT_DEVICE: RefCell<Option<PjrtDevice>> = const { RefCell::new(None) };
}

/// Return the thread-local default PJRT device installed by [`default_device`], if any.
pub fn current_default_device() -> Option<PjrtDevice> {
    DEFAULT_DEVICE.with(|cell| cell.borrow().clone())
}

/// Run `fun` with `device` installed as the thread-local default PJRT device
/// (upstream `jax.default_device`). Pass `None` to clear an outer override.
pub fn default_device<R>(device: impl Into<Option<PjrtDevice>>, fun: impl FnOnce() -> R) -> R {
    struct Guard(Option<PjrtDevice>);
    impl Drop for Guard {
        fn drop(&mut self) {
            DEFAULT_DEVICE.with(|cell| *cell.borrow_mut() = self.0.take());
        }
    }
    let prev = DEFAULT_DEVICE.with(|cell| std::mem::replace(&mut *cell.borrow_mut(), device.into()));
    let _guard = Guard(prev);
    fun()
}

/// Run a closure with JIT disabled for both public and legacy callables.
pub fn disable_jit<R>(fun: impl FnOnce() -> R) -> R {
    struct Guard;
    impl Drop for Guard {
        fn drop(&mut self) {
            DISABLE_JIT_DEPTH.with(|depth| depth.set(depth.get() - 1));
        }
    }
    DISABLE_JIT_DEPTH.with(|depth| depth.set(depth.get() + 1));
    let _guard = Guard;
    core::disable_jit(fun)
}

fn output_error(expected: usize, actual: usize) -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::ValueError,
        format!("expected {expected} array outputs, got {actual}"),
    ))
}

/// Output representation shared by the public transform adapters.
#[doc(hidden)]
pub trait ArrayOutput: Sized {
    fn into_values(self) -> Result<Vec<CoreIrValue>, CoreIrError>;
    fn from_arrays(arrays: Vec<Array>) -> Result<Self, CoreIrError>;
}

impl ArrayOutput for Array {
    fn into_values(self) -> Result<Vec<CoreIrValue>, CoreIrError> {
        Ok(vec![self.to_core()?])
    }

    fn from_arrays(mut arrays: Vec<Array>) -> Result<Self, CoreIrError> {
        if arrays.len() != 1 {
            return Err(output_error(1, arrays.len()));
        }
        Ok(arrays.pop().expect("checked output count"))
    }
}

impl ArrayOutput for (Array, Array) {
    fn into_values(self) -> Result<Vec<CoreIrValue>, CoreIrError> {
        Ok(vec![self.0.to_core()?, self.1.to_core()?])
    }

    fn from_arrays(mut arrays: Vec<Array>) -> Result<Self, CoreIrError> {
        if arrays.len() != 2 {
            return Err(output_error(2, arrays.len()));
        }
        let second = arrays.pop().expect("checked output count");
        let first = arrays.pop().expect("checked output count");
        Ok((first, second))
    }
}

macro_rules! tuple_array_output {
    ($count:expr; $($idx:tt : $var:ident),+) => {
        impl ArrayOutput for ($(tuple_array_output!(@ty $var)),+) {
            fn into_values(self) -> Result<Vec<CoreIrValue>, CoreIrError> {
                Ok(vec![$(self.$idx.to_core()?),+])
            }

            fn from_arrays(arrays: Vec<Array>) -> Result<Self, CoreIrError> {
                if arrays.len() != $count {
                    return Err(output_error($count, arrays.len()));
                }
                let mut it = arrays.into_iter();
                Ok(($({ let _ = stringify!($var); it.next().expect("checked output count") }),+))
            }
        }
    };
    (@ty $var:ident) => { Array };
}

tuple_array_output!(3; 0: a, 1: b, 2: c);
tuple_array_output!(4; 0: a, 1: b, 2: c, 3: d);
tuple_array_output!(5; 0: a, 1: b, 2: c, 3: d, 4: e);
tuple_array_output!(6; 0: a, 1: b, 2: c, 3: d, 4: e, 5: f);

impl ArrayOutput for Vec<Array> {
    fn into_values(self) -> Result<Vec<CoreIrValue>, CoreIrError> {
        self.iter().map(Array::to_core).collect()
    }

    fn from_arrays(arrays: Vec<Array>) -> Result<Self, CoreIrError> {
        Ok(arrays)
    }
}

/// Tree of `Array` leaves supported by `grad_tree` / `value_and_grad_tree`.
pub trait ArrayTree: Clone {
    fn flatten_arrays(&self, out: &mut Vec<Array>);
    fn unflatten_arrays(
        &self,
        iter: &mut impl Iterator<Item = Array>,
    ) -> Result<Self, CoreIrError>;
}

impl ArrayTree for Array {
    fn flatten_arrays(&self, out: &mut Vec<Array>) {
        out.push(self.clone());
    }

    fn unflatten_arrays(
        &self,
        iter: &mut impl Iterator<Item = Array>,
    ) -> Result<Self, CoreIrError> {
        iter.next().ok_or_else(|| output_error(1, 0))
    }
}

impl<T: ArrayTree> ArrayTree for Vec<T> {
    fn flatten_arrays(&self, out: &mut Vec<Array>) {
        for item in self {
            item.flatten_arrays(out);
        }
    }

    fn unflatten_arrays(
        &self,
        iter: &mut impl Iterator<Item = Array>,
    ) -> Result<Self, CoreIrError> {
        self.iter()
            .map(|item| item.unflatten_arrays(iter))
            .collect()
    }
}

impl<T: ArrayTree, const N: usize> ArrayTree for [T; N] {
    fn flatten_arrays(&self, out: &mut Vec<Array>) {
        for item in self {
            item.flatten_arrays(out);
        }
    }

    fn unflatten_arrays(
        &self,
        iter: &mut impl Iterator<Item = Array>,
    ) -> Result<Self, CoreIrError> {
        let items = self
            .iter()
            .map(|item| item.unflatten_arrays(iter))
            .collect::<Result<Vec<_>, _>>()?;
        items
            .try_into()
            .map_err(|_| runtime_error("array tree length mismatch"))
    }
}

macro_rules! tuple_array_tree {
    ($($idx:tt : $ty:ident),+) => {
        impl<$($ty: ArrayTree),+> ArrayTree for ($($ty),+) {
            fn flatten_arrays(&self, out: &mut Vec<Array>) {
                $(self.$idx.flatten_arrays(out);)+
            }

            fn unflatten_arrays(
                &self,
                iter: &mut impl Iterator<Item = Array>,
            ) -> Result<Self, CoreIrError> {
                Ok(($(self.$idx.unflatten_arrays(iter)?),+))
            }
        }
    };
}

tuple_array_tree!(0: T0, 1: T1);
tuple_array_tree!(0: T0, 1: T1, 2: T2);
tuple_array_tree!(0: T0, 1: T1, 2: T2, 3: T3);
tuple_array_tree!(0: T0, 1: T1, 2: T2, 3: T3, 4: T4);
tuple_array_tree!(0: T0, 1: T1, 2: T2, 3: T3, 4: T4, 5: T5);

struct SliceCallable<F> {
    fun: F,
}

impl<F, R> JaxCallable for SliceCallable<F>
where
    F: Fn(&[Array]) -> R,
    R: ArrayOutput,
{
    fn call_values(&self, args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
        let arrays = args
            .iter()
            .cloned()
            .map(Array::from_core)
            .collect::<Result<Vec<_>, _>>()?;
        (self.fun)(&arrays).into_values()
    }
}

fn arrays_to_core(arrays: &[&Array]) -> Result<Vec<CoreIrValue>, CoreIrError> {
    arrays.iter().map(|a| a.to_core()).collect()
}

fn core_to_arrays(values: Vec<CoreIrValue>) -> Result<Vec<Array>, CoreIrError> {
    values.into_iter().map(Array::from_core).collect()
}

/// Forward-mode JVP for `Array`-facing callables, delegating to [`core::jvp`].

mod transforms;
mod legacy;
pub use transforms::*;
pub use legacy::*;

#[cfg(test)]
mod tests;
