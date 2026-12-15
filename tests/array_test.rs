use std::sync::Arc;

use jax::_src::abstract_arrays::AbstractifyHostValue;
use jax::_src::api::{ApiDiffProvider, detect_parent_trace};
use jax::_src::core::{CoreIrValue, SourceErrorClass, TraceTag};
use jax::_src::dtypes::{DType, DtypeConfig};
use jax::_src::interpreters::ad::{JVPTrace, JVPTracer};
use jax::_src::interpreters::batching::{
    AxisData, BatchDim, BatchProvider, BatchTrace, BatchTracer,
};
use jax::{Array, ArrayData, array_val, as_array, default_array_provider};

#[test]
fn array_constructors_empty_shapes_weak_types_complex_nan_inf_and_casts() {
    let s = Array::from_scalar_f64(3.5).with_weak_type(true);
    assert_eq!(s.shape(), &[] as &[usize]);
    assert_eq!(s.dtype(), DType::Float64);
    assert!(s.weak_type());
    assert_eq!(s.item_f64().unwrap(), 3.5);
    assert_eq!(s.aval().str_short(false, false), "float64[]");
    assert!(s.abstractify(&DtypeConfig::default()).unwrap().weak_type());

    let empty = Array::zeros(&[0, 3], DType::Float32).unwrap();
    assert_eq!(empty.shape(), &[0, 3]);
    assert_eq!(empty.size(), 0);
    assert_eq!(empty.to_f64_vec().unwrap(), Vec::<f64>::new());
    let empty_err = empty.item_f64().unwrap_err();
    assert_eq!(empty_err.class, SourceErrorClass::ValueError);

    let bad_len = Array::from_vec_f64(vec![2, 2], vec![1.0, 2.0, 3.0]).unwrap_err();
    assert_eq!(bad_len.class, SourceErrorClass::ValueError);

    let specials =
        Array::from_vec_f64(vec![3], vec![f64::NAN, f64::INFINITY, f64::NEG_INFINITY]).unwrap();
    let specials_f32 = specials.cast(DType::Float32, false).unwrap();
    let vals = specials_f32.to_f64_vec().unwrap();
    assert!(vals[0].is_nan());
    assert_eq!(vals[1], f64::INFINITY);
    assert_eq!(vals[2], f64::NEG_INFINITY);

    let i_arr = Array::from_vec_i32(vec![2], vec![-1, 7]).unwrap();
    let u_arr = i_arr.cast(DType::Uint8, false).unwrap();
    assert_eq!(u_arr.to_i64_vec().unwrap(), vec![255, 7]);
    let b_arr = Array::from_vec_i32(vec![3], vec![0, 5, -2])
        .unwrap()
        .cast(DType::Bool, false)
        .unwrap();
    assert_eq!(b_arr.to_bool_vec().unwrap(), vec![false, true, true]);

    let c = Array::from_vec_c64(vec![2], vec![[1.5, -2.5], [0.0, 4.0]]).unwrap();
    assert_eq!(c.dtype(), DType::Complex64);
    assert_eq!(c.to_c128_vec().unwrap(), vec![[1.5, -2.5], [0.0, 4.0]]);
    let c128 = c.cast(DType::Complex128, false).unwrap();
    assert_eq!(
        c128.data(),
        &ArrayData::Complex128(vec![[1.5, -2.5], [0.0, 4.0]])
    );
}

#[test]
fn array_layout_ops_and_delete_lifecycle() {
    let a = Array::from_vec_i32(vec![2, 3], vec![1, 2, 3, 4, 5, 6]).unwrap();
    let transposed = a.transpose_host(&[1, 0]).unwrap();
    assert_eq!(transposed.shape(), &[3, 2]);
    assert_eq!(transposed.to_i64_vec().unwrap(), vec![1, 4, 2, 5, 3, 6]);

    let reshaped = transposed.reshape_host(vec![6]).unwrap();
    assert_eq!(reshaped.to_i64_vec().unwrap(), vec![1, 4, 2, 5, 3, 6]);
    assert!(reshaped.reshape_host(vec![5]).is_err());

    let b = Array::from_vec_i32(vec![1, 3], vec![10, 20, 30]).unwrap();
    let bcast = b.broadcast_in_dim_host(vec![2, 3], &[0, 1]).unwrap();
    assert_eq!(bcast.to_i64_vec().unwrap(), vec![10, 20, 30, 10, 20, 30]);
    let summed = a.add_host(&bcast).unwrap();
    assert_eq!(summed.to_i64_vec().unwrap(), vec![11, 22, 33, 14, 25, 36]);

    let sliced = summed.slice_host(&[0, 1], &[2, 3], &[1, 2]).unwrap();
    assert_eq!(sliced.shape(), &[2, 1]);
    assert_eq!(sliced.to_i64_vec().unwrap(), vec![22, 25]);
    let squeezed = sliced.squeeze_host(&[1]).unwrap();
    assert_eq!(squeezed.shape(), &[2]);
    let expanded = squeezed.expand_dims_host(&[0]).unwrap();
    assert_eq!(expanded.shape(), &[1, 2]);

    let cat = Array::concatenate_host(&[&expanded, &expanded], 0).unwrap();
    assert_eq!(cat.shape(), &[2, 2]);
    let rev = cat.rev_host(&[1]).unwrap();
    assert_eq!(rev.to_i64_vec().unwrap(), vec![25, 22, 25, 22]);

    let pv = Array::from_scalar_i32(99);
    let padded = squeezed.pad_host(&pv, &[(1, 1, 1)]).unwrap();
    assert_eq!(padded.to_i64_vec().unwrap(), vec![99, 22, 99, 25, 99]);

    let axis_sum = a.sum_axis_host(&[0]).unwrap();
    assert_eq!(axis_sum.shape(), &[3]);
    assert_eq!(axis_sum.to_i64_vec().unwrap(), vec![5, 7, 9]);

    let stacked = Array::stack_host(&[&squeezed, &squeezed], 1).unwrap();
    assert_eq!(stacked.shape(), &[2, 2]);
    let moved = stacked.moveaxis_host(1, 0).unwrap();
    assert_eq!(moved.shape(), &[2, 2]);

    // Delete marks live buffer inaccessible
    let victim = Array::from_scalar_f64(1.0);
    assert!(!victim.is_deleted());
    victim.delete();
    assert!(victim.is_deleted());
    assert_eq!(
        victim.to_f64_vec().unwrap_err().class,
        SourceErrorClass::RuntimeError
    );
}

#[test]
fn array_runtime_provider_basis_batching_and_innermost_trace_detection() {
    let prov = default_array_provider();
    let v = array_val(Array::from_vec_f64(vec![3], vec![10.0, 20.0, 30.0]).unwrap());
    let basis = prov.standard_basis(&[v]).unwrap().unwrap();
    assert_eq!(basis.len(), 3);
    let cols: Vec<CoreIrValue> = basis.into_iter().map(|mut b| b.remove(0)).collect();
    let stacked = prov.stack_vectors(cols).unwrap();
    let stacked_arr = as_array(&stacked).unwrap();
    assert_eq!(stacked_arr.shape(), &[3, 3]);
    assert_eq!(
        stacked_arr.to_f64_vec().unwrap(),
        vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    );

    let full_aval = BatchProvider::typeof_val(
        prov.as_ref(),
        &array_val(Array::zeros(&[2, 5, 4], DType::Float32).unwrap()),
    )
    .unwrap();
    let mapped = prov.mapped_aval(5, 1, &full_aval).unwrap();
    assert_eq!(mapped.str_short(false, false).unwrap(), "float32[2,4]");
    let unmapped = prov.unmapped_aval(5, 1, &mapped, None).unwrap();
    assert_eq!(unmapped.str_short(false, false).unwrap(), "float32[2,5,4]");

    // Deepest trace detection picks inner trace even when outer tracer is arg 0
    let outer = JVPTrace::new(None, TraceTag::new());
    let inner_parent: CoreIrValue = Arc::new(outer.clone());
    let inner = BatchTrace::new(
        Some(inner_parent),
        TraceTag::new(),
        AxisData::new(None, 2, None, None),
    );
    let outer_tracer: CoreIrValue = Arc::new(
        JVPTracer::new(
            &outer,
            array_val(Array::from_scalar_f64(2.0)),
            array_val(Array::from_scalar_f64(1.0)),
            prov.as_ref(),
        )
        .unwrap(),
    );
    let inner_tracer: CoreIrValue = Arc::new(
        BatchTracer::new(
            &inner,
            array_val(Array::from_vec_f64(vec![2], vec![1.0, 2.0]).unwrap()),
            BatchDim::Axis(0),
            None,
            prov.as_ref(),
        )
        .unwrap(),
    );
    let detected = detect_parent_trace(&[outer_tracer, inner_tracer]).unwrap();
    assert!(
        detected
            .downcast_ref::<jax::_src::core::TraceRef<BatchTrace>>()
            .is_some()
    );
}
