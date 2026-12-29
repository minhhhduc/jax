use super::*;
use crate::_src::core::{CoreIrError, CoreIrValue};
use crate::_src::dtypes::DType;
use crate::Array;


    #[test]
    fn array_wrappers_cover_all_new_numpy_ops() {
        // Higher-ranked fn-pointer checks for both CoreIrValue and Array
        let _u_core: fn(&CoreIrValue) -> Result<CoreIrValue, CoreIrError> = log10;
        let _u_arr: fn(&Array) -> Array = log10;
        let _b_core: fn(&CoreIrValue, &CoreIrValue) -> Result<CoreIrValue, CoreIrError> =
            bitwise_and;
        let _b_arr: fn(&Array, &Array) -> Array = bitwise_and;

        // Ufuncs
        let a = array([7_i32, 8, 9]);
        let b = array([3_i32, 3, 4]);
        assert_eq!(mod_(&a, &b).as_i32_vec().unwrap(), vec![1, 2, 1]);
        assert_eq!(bitwise_and(&a, &b).as_i32_vec().unwrap(), vec![3, 0, 0]);
        assert_eq!(bitwise_or(&a, &b).as_i32_vec().unwrap(), vec![7, 11, 13]);
        assert_eq!(bitwise_xor(&a, &b).as_i32_vec().unwrap(), vec![4, 11, 13]);
        assert_eq!(invert(&array([0_i32, -1])).as_i32_vec().unwrap(), vec![-1, 0]);
        assert_eq!(left_shift(&array([1_i32, 2]), &array([2_i32, 3])).as_i32_vec().unwrap(), vec![4, 16]);
        assert_eq!(right_shift(&array([8_i32, 16]), &array([1_i32, 2])).as_i32_vec().unwrap(), vec![4, 4]);
        assert_eq!(log10(&array([1.0_f32, 100.0])).as_f32_vec().unwrap(), vec![0.0, 2.0]);
        assert_eq!(rint(&array([1.5_f32, 2.5])).as_f32_vec().unwrap(), vec![2.0, 2.0]);
        let special = array([1.0_f32, f32::NAN, f32::INFINITY]);
        assert_eq!(isnan(&special).shape(), &[3]);
        assert_eq!(isinf(&special).shape(), &[3]);
        assert_eq!(isfinite(&special).shape(), &[3]);
        assert_eq!(nan_to_num(&special, 0.0, 9.0, -9.0).as_f32_vec().unwrap(), vec![1.0, 0.0, 9.0]);

        // Creation
        assert_eq!(empty_like(&a, None).shape(), &[3]);
        assert_eq!(empty_array(&[2, 3], DType::Float32).shape(), &[2, 3]);
        assert_eq!(logspace_array(0.0, 2.0, 3, 10.0, true, DType::Float32).shape(), &[3]);
        assert_eq!(geomspace_array(1.0, 100.0, 3, true, DType::Float32).shape(), &[3]);
        assert_eq!(identity_array(3, DType::Float32).shape(), &[3, 3]);
        assert_eq!(tri_array(3, None, 0, DType::Float32).shape(), &[3, 3]);

        // Rounding / math / indexing
        let f = array([1.25_f32, -2.75, 3.5]);
        assert_eq!(round(&f, 0).as_f32_vec().unwrap(), vec![1.0, -3.0, 4.0]);
        assert_eq!(trunc(&f).as_f32_vec().unwrap(), vec![1.0, -2.0, 3.0]);
        assert_eq!(fix(&f).as_f32_vec().unwrap(), vec![1.0, -2.0, 3.0]);
        assert_eq!(diff(&array([1.0_f32, 4.0, 9.0]), 1, -1, None, None).as_f32_vec().unwrap(), vec![3.0, 5.0]);
        assert_eq!(gradient(&array([1.0_f32, 2.0, 4.0]), 1.0).shape(), &[3]);
        assert_eq!(interp(&array([1.5_f32]), &array([1.0_f32, 2.0]), &array([10.0_f32, 20.0]), None, None).as_f32_vec().unwrap(), vec![15.0]);
        assert_eq!(roll(&a, &[1], None).as_i32_vec().unwrap(), vec![9, 7, 8]);
        assert_eq!(flip(&a, None).as_i32_vec().unwrap(), vec![9, 8, 7]);
        assert_eq!(pad(&array([1.0_f32, 2.0]), &[(1, 1)], &array(0.0_f32)).as_f32_vec().unwrap(), vec![0.0, 1.0, 2.0, 0.0]);
        assert_eq!(take(&a, &[2, 0], Some(0)).as_i32_vec().unwrap(), vec![9, 7]);
        let m = array([[1.0_f32, 2.0], [3.0, 4.0]]);
        assert_eq!(take_along_axis(&m, &array([[1_i32], [0]]), Some(1), true, "fill", None).as_f32_vec().unwrap(), vec![2.0, 3.0]);
        assert_eq!(argwhere(&array([0_i32, 5, 0, 2])).shape(), &[2, 1]);
        assert_eq!(bincount(&array([0_i32, 1, 1, 2]), None, 0).shape(), &[3]);
        assert_eq!(resize(&array([1_i32, 2]), &[2, 2]).as_i32_vec().unwrap(), vec![1, 2, 1, 2]);
        let t3 = zeros(&[2, 3, 4], DType::Float32);
        assert_eq!(moveaxis(&t3, 0, 2).shape(), &[3, 4, 2]);
        assert_eq!(rollaxis(&t3, 2, 0).shape(), &[4, 2, 3]);
        assert_eq!(repeat(&array([1_i32, 2]), 2, Some(0)).as_i32_vec().unwrap(), vec![1, 1, 2, 2]);
        assert_eq!(cov(&array([1.0_f32, 2.0, 3.0]), 1.0).shape(), &[] as &[usize]);
        assert_eq!(corrcoef(&array([1.0_f32, 2.0, 3.0])).shape(), &[] as &[usize]);
        assert_eq!(average(&array([1.0_f32, 3.0]), None, None, false).as_f32_vec().unwrap(), vec![2.0]);
        assert_eq!(nonzero_arrays(&array([0_i32, 2, 0, 4]), None, None)[0].as_i32_vec().unwrap(), vec![1, 3]);
        let (hist, edges) = histogram_array(&array([0.5_f32, 1.5, 2.5]), 3, Some((0.0, 3.0)));
        assert_eq!(hist.shape(), &[3]);
        assert_eq!(edges.shape(), &[4]);

        // Stats & cumulative
        let s = array([1.0_f32, 2.0, 3.0, 4.0]);
        assert_eq!(median(&s).as_f32_vec().unwrap(), vec![2.5]);
        assert_eq!(quantile(&s, 0.5, false).as_f32_vec().unwrap(), vec![2.5]);
        assert_eq!(percentile(&s, 50.0, false).as_f32_vec().unwrap(), vec![2.5]);
        assert_eq!(cumsum(&s, Some(0), None).as_f32_vec().unwrap(), vec![1.0, 3.0, 6.0, 10.0]);
        assert_eq!(cumprod(&s, Some(0), None).as_f32_vec().unwrap(), vec![1.0, 2.0, 6.0, 24.0]);
        assert_eq!(nancumsum(&array([1.0_f32, f32::NAN, 2.0]), Some(0)).as_f32_vec().unwrap(), vec![1.0, 1.0, 3.0]);
        assert_eq!(nancumprod(&array([2.0_f32, f32::NAN, 3.0]), Some(0)).as_f32_vec().unwrap(), vec![2.0, 2.0, 6.0]);
        assert_eq!(count_nonzero(&array([0_i32, 1, 2, 0]), None, false).as_i32_vec().unwrap(), vec![2]);

        // Sorting
        let u = array([3_i32, 1, 2]);
        assert_eq!(sort(&u, Some(0), true, false).as_i32_vec().unwrap(), vec![1, 2, 3]);
        assert_eq!(argsort(&u, Some(0), true, false).as_i32_vec().unwrap(), vec![1, 2, 0]);
        assert_eq!(partition(&u, 1, 0).shape(), &[3]);
        assert_eq!(argpartition(&u, 1, 0).shape(), &[3]);
        assert_eq!(searchsorted(&array([1_i32, 2, 4]), &array([3_i32]), "left", None).as_i32_vec().unwrap(), vec![2]);
        assert_eq!(lexsort_arrays(&[&array([1_i32, 0]), &array([2_i32, 2])], -1, 100).as_i32_vec().unwrap(), vec![1, 0]);

        // Contractions & einsum
        let v1 = array([1.0_f32, 2.0]);
        let v2 = array([3.0_f32, 4.0]);
        assert_eq!(vdot(&v1, &v2).as_f32_vec().unwrap(), vec![11.0]);
        assert_eq!(inner(&v1, &v2).as_f32_vec().unwrap(), vec![11.0]);
        assert_eq!(outer(&v1, &v2).as_f32_vec().unwrap(), vec![3.0, 4.0, 6.0, 8.0]);
        assert_eq!(tensordot(&v1, &v2, &[0], &[0]).as_f32_vec().unwrap(), vec![11.0]);
        assert_eq!(einsum_arrays("i,i->", &[&v1, &v2]).as_f32_vec().unwrap(), vec![11.0]);

        // Setops
        let s1 = array([1_i32, 2, 3]);
        let s2 = array([2_i32, 3, 4]);
        assert_eq!(union1d(&s1, &s2).as_i32_vec().unwrap(), vec![1, 2, 3, 4]);
        assert_eq!(intersect1d(&s1, &s2).as_i32_vec().unwrap(), vec![2, 3]);
        assert_eq!(setdiff1d(&s1, &s2).as_i32_vec().unwrap(), vec![1]);
        assert_eq!(setxor1d(&s1, &s2).as_i32_vec().unwrap(), vec![1, 4]);
        assert_eq!(isin(&s1, &s2, false).shape(), &[3]);
        let uniq = unique_array(&array([3_i32, 1, 2, 1]), true, true, true, None, false, None, None);
        assert_eq!(uniq.values.as_i32_vec().unwrap(), vec![1, 2, 3]);
        assert!(uniq.indices.is_some() && uniq.inverse.is_some() && uniq.counts.is_some());

        // Slice / multi-array helpers
        assert_eq!(vstack_arrays(&[&v1, &v2]).shape(), &[2, 2]);
        assert_eq!(hstack_arrays(&[&v1, &v2]).shape(), &[4]);
        assert_eq!(dstack_arrays(&[&v1, &v2]).shape(), &[1, 2, 2]);
        assert_eq!(column_stack_arrays(&[&v1, &v2]).shape(), &[2, 2]);
        assert_eq!(broadcast_arrays_vec(&[&v1, &array(1.0_f32)])[1].shape(), &[2]);
        assert_eq!(split_arrays(&s, 2, 0).len(), 2);
        assert_eq!(array_split_arrays(&u, 2, 0).len(), 2);
        assert_eq!(hsplit_arrays(&m, 2).len(), 2);
        assert_eq!(vsplit_arrays(&m, 2).len(), 2);
        assert_eq!(dsplit_arrays(&zeros(&[1, 1, 2], DType::Float32), 2).len(), 2);
        assert_eq!(meshgrid_arrays(&[&v1, &v2], "xy").len(), 2);
        assert_eq!(choose_arrays(&array([0_i32, 1]), &[&v1, &v2]).as_f32_vec().unwrap(), vec![1.0, 4.0]);
        let cond = array([true, false]);
        assert_eq!(select_arrays(&[&cond], &[&v1], &array(0.0_f32)).as_f32_vec().unwrap(), vec![1.0, 0.0]);
    }

    #[test]
    fn array_wrappers_cover_all_extra_numpy_ops() {
        // Higher-ranked fn-pointer coercion checks for CoreIrValue and Array
        let _u_c: fn(&CoreIrValue) -> Result<CoreIrValue, CoreIrError> = positive;
        let _u_a: fn(&Array) -> Array = positive;
        let _b_c: fn(&CoreIrValue, &CoreIrValue) -> Result<CoreIrValue, CoreIrError> = true_divide;
        let _b_a: fn(&Array, &Array) -> Array = true_divide;
        let _t_c: fn(&CoreIrValue) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> = modf;
        let _t_a: fn(&Array) -> (Array, Array) = modf;
        let _dm_c: fn(&CoreIrValue, &CoreIrValue) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> = divmod;
        let _dm_a: fn(&Array, &Array) -> (Array, Array) = divmod;
        let _v_c: fn(&CoreIrValue) -> Result<Vec<CoreIrValue>, CoreIrError> = diag_indices_from;
        let _v_a: fn(&Array) -> Vec<Array> = diag_indices_from;
        let _s_c: fn(&CoreIrValue) -> Result<usize, CoreIrError> = ndim;
        let _s_a: fn(&Array) -> usize = ndim;

        // 1. asarray (legacy CoreIrValue + Array + asarray_array)
        let legacy: CoreIrValue = asarray([1.0_f32, 2.0]).unwrap();
        assert_eq!(shape(&legacy).unwrap(), vec![2]);
        let a = array([1.0_f32, 2.0, 3.0]);
        assert_eq!(asarray(&a).as_f32_vec().unwrap(), vec![1.0, 2.0, 3.0]);
        assert_eq!(asarray(a.clone()).as_f32_vec().unwrap(), vec![1.0, 2.0, 3.0]);
        assert_eq!(asarray_array([4.0_f32, 5.0]).as_f32_vec().unwrap(), vec![4.0, 5.0]);

        // 2. 19 ufuncs
        assert_eq!(true_divide(&array([3_i32]), &array([2_i32])).as_f32_vec().unwrap(), vec![1.5]);
        assert_eq!(positive(&a).as_f32_vec().unwrap(), vec![1.0, 2.0, 3.0]);
        assert!((deg2rad(&array([180.0_f32])).as_f32_vec().unwrap()[0] - std::f32::consts::PI).abs() < 1e-5);
        assert!((radians(&array([180.0_f32])).as_f32_vec().unwrap()[0] - std::f32::consts::PI).abs() < 1e-5);
        assert!((rad2deg(&array([std::f32::consts::PI])).as_f32_vec().unwrap()[0] - 180.0).abs() < 1e-4);
        assert!((degrees(&array([std::f32::consts::PI])).as_f32_vec().unwrap()[0] - 180.0).abs() < 1e-4);
        assert_eq!(absolute(&array([-3.0_f32, 4.0])).as_f32_vec().unwrap(), vec![3.0, 4.0]);
        assert_eq!(fabs(&array([-3.0_f32, 4.0])).as_f32_vec().unwrap(), vec![3.0, 4.0]);
        let infs = array([f32::INFINITY, f32::NEG_INFINITY, 0.0]);
        assert_eq!(isposinf(&infs).shape(), &[3]);
        assert_eq!(isneginf(&infs).shape(), &[3]);
        let (q, r) = divmod(&array([7_i32]), &array([3_i32]));
        assert_eq!((q.as_i32_vec().unwrap(), r.as_i32_vec().unwrap()), (vec![2], vec![1]));
        assert_eq!(ldexp(&array([1.5_f32]), &array([2_i32])).as_f32_vec().unwrap(), vec![6.0]);
        assert_eq!(bitwise_not(&array([0_i32, -1])).as_i32_vec().unwrap(), vec![-1, 0]);
        assert_eq!(bitwise_invert(&array([0_i32, -1])).as_i32_vec().unwrap(), vec![-1, 0]);
        assert_eq!(real(&a).as_f32_vec().unwrap(), vec![1.0, 2.0, 3.0]);
        assert_eq!(imag(&a).as_f32_vec().unwrap(), vec![0.0, 0.0, 0.0]);
        assert_eq!(conj(&a).as_f32_vec().unwrap(), vec![1.0, 2.0, 3.0]);
        assert_eq!(conjugate(&a).as_f32_vec().unwrap(), vec![1.0, 2.0, 3.0]);
        assert_eq!(float_power(&array([2_i32]), &array([3_i32])).as_f32_vec().unwrap(), vec![8.0]);

        // 3. 9 NaN/ptp reductions
        let nan_v = array([1.0_f32, f32::NAN, 5.0]);
        assert_eq!(ptp(&array([2.0_f32, 9.0, 4.0]), None, false).as_f32_vec().unwrap(), vec![7.0]);
        assert_eq!(nansum(&nan_v, None, false).as_f32_vec().unwrap(), vec![6.0]);
        assert_eq!(nanprod(&nan_v, None, false).as_f32_vec().unwrap(), vec![5.0]);
        assert_eq!(nanmin(&nan_v, None, false).as_f32_vec().unwrap(), vec![1.0]);
        assert_eq!(nanmax(&nan_v, None, false).as_f32_vec().unwrap(), vec![5.0]);
        assert_eq!(nanmean(&nan_v, None, false).as_f32_vec().unwrap(), vec![3.0]);
        assert_eq!(nanvar(&nan_v, None, 0.0, false).as_f32_vec().unwrap(), vec![4.0]);
        assert_eq!(nanstd(&nan_v, None, 0.0, false).as_f32_vec().unwrap(), vec![2.0]);
        assert_eq!(nanmedian(&nan_v).as_f32_vec().unwrap(), vec![3.0]);

        // 4. 3 indexing ops
        assert_eq!(put(&a, &[1], &array([9.0_f32]), "clip").as_f32_vec().unwrap(), vec![1.0, 9.0, 3.0]);
        assert_eq!(place(&a, &array([true, false, true]), &array([8.0_f32])).as_f32_vec().unwrap(), vec![8.0, 2.0, 8.0]);
        let m2 = array([[1.0_f32, 2.0], [3.0, 4.0]]);
        assert_eq!(
            put_along_axis(&m2, &array([[1_i32], [0]]), &array([[9.0_f32], [8.0]]), 1).as_f32_vec().unwrap(),
            vec![1.0, 9.0, 8.0, 4.0]
        );

        // 5. 2 contractions
        let v1 = array([1.0_f32, 2.0]);
        let v2 = array([3.0_f32, 4.0]);
        assert_eq!(kron(&v1, &v2).as_f32_vec().unwrap(), vec![3.0, 4.0, 6.0, 8.0]);
        assert_eq!(vecdot(&v1, &v2).as_f32_vec().unwrap(), vec![11.0]);

        // 6. 5 window creation helpers
        assert_eq!(blackman_array(5).shape(), &[5]);
        assert_eq!(bartlett_array(5).shape(), &[5]);
        assert_eq!(hamming_array(5).shape(), &[5]);
        assert_eq!(hanning_array(5).shape(), &[5]);
        assert_eq!(kaiser_array(5, 2.0).shape(), &[5]);

        // 7. All 52 lax_numpy ops
        assert_eq!(concatenate(&[&v1, &v2], 0).as_f32_vec().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(row_stack(&[&v1, &v2]).shape(), &[2, 2]);
        assert_eq!(rot90(&m2, 1, (0, 1)).as_f32_vec().unwrap(), vec![2.0, 4.0, 1.0, 3.0]);
        assert_eq!(append(&v1, &v2, None).as_f32_vec().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(ndim(&m2), 2);
        assert_eq!(shape(&m2), vec![2, 2]);
        assert_eq!(size(&m2, None), 4);
        assert_eq!(size(&m2, Some(0)), 2);
        assert_eq!(isclose(&v1, &v1, 1e-5, 1e-5).shape(), &[2]);
        assert_eq!(allclose(&v1, &v1, 1e-5, 1e-5).shape(), &[] as &[usize]);
        assert_eq!(signbit(&array([-1.0_f32, 1.0])).shape(), &[2]);
        assert_eq!(sinc(&array([0.0_f32])).as_f32_vec().unwrap(), vec![1.0]);
        assert_eq!(heaviside(&array([-1.0_f32, 0.0, 1.0]), &array([0.5_f32])).as_f32_vec().unwrap(), vec![0.0, 0.5, 1.0]);
        assert_eq!(copysign(&array([3.0_f32, -4.0]), &array([-1.0_f32, 1.0])).as_f32_vec().unwrap(), vec![-3.0, 4.0]);
        assert_eq!(around(&array([1.25_f32, 2.75]), 0).as_f32_vec().unwrap(), vec![1.0, 3.0]);
        assert_eq!(angle(&array([1.0_f32, -1.0]), false).shape(), &[2]);
        assert_eq!(unstack(&m2, 0).len(), 2);
        assert_eq!(trapezoid(&a, None, 1.0).as_f32_vec().unwrap(), vec![4.0]);
        assert_eq!(diag_indices_arrays(3, 2).len(), 2);
        assert_eq!(triu_indices_array(2, 0, None).0.shape(), &[3]);
        assert_eq!(tril_indices_array(2, 0, None).0.shape(), &[3]);
        assert_eq!(digitize(&array([0.5_f32, 1.5]), &array([0.0_f32, 1.0, 2.0]), false).shape(), &[2]);
        assert_eq!(unwrap(&array([0.0_f32, 0.1]), None, 2.0 * std::f64::consts::PI).shape(), &[2]);
        assert_eq!(convolve(&v1, &v2, "full").as_f32_vec().unwrap(), vec![3.0, 10.0, 8.0]);
        assert_eq!(correlate(&v1, &v2, "valid").as_f32_vec().unwrap(), vec![11.0]);
        assert_eq!(cross(&array([1.0_f32, 0.0, 0.0]), &array([0.0_f32, 1.0, 0.0])).as_f32_vec().unwrap(), vec![0.0, 0.0, 1.0]);
        let rmi = ravel_multi_index(&[&array([0_i32, 1]), &array([1_i32, 2])], &[2, 3]);
        assert_eq!(rmi.as_i32_vec().unwrap(), vec![1, 5]);
        assert_eq!(unravel_index(&rmi, &[2, 3]).len(), 2);
        assert_eq!(nanargmax(&nan_v), 2);
        assert_eq!(nanargmin(&nan_v), 0);
        assert!(isscalar(&array(1.0_f32)));
        assert!(!isscalar(&a));
        assert_eq!(iscomplex(&a).shape(), &[3]);
        assert_eq!(isreal(&a).shape(), &[3]);
        assert_eq!(ediff1d(&a).as_f32_vec().unwrap(), vec![1.0, 1.0]);
        assert_eq!(flatnonzero(&array([0.0_f32, 2.0, 0.0, -1.0])).as_i32_vec().unwrap(), vec![1, 3]);
        assert_eq!(indices_array(&[2, 3]).shape(), &[2, 2, 3]);
        assert_eq!(diag_indices_from(&m2).len(), 2);
        assert_eq!(triu_indices_from(&m2, 0).0.shape(), &[3]);
        assert_eq!(tril_indices_from(&m2, 0).0.shape(), &[3]);
        assert_eq!(trim_zeros(&array([0.0_f32, 1.0, 2.0, 0.0]), "fb").as_f32_vec().unwrap(), vec![1.0, 2.0]);
        assert_eq!(extract(&array([0.0_f32, 1.0, 1.0]), &a).as_f32_vec().unwrap(), vec![2.0, 3.0]);
        assert_eq!(compress(&array([0.0_f32, 1.0]), &m2, Some(0)).as_f32_vec().unwrap(), vec![3.0, 4.0]);
        assert_eq!(histogram_bin_edges(&a, 2, Some((1.0, 3.0))).as_f32_vec().unwrap(), vec![1.0, 2.0, 3.0]);
        assert_eq!(vander(&v1, Some(3), true).shape(), &[2, 3]);
        let packed = packbits(&array([1_i32, 0, 1, 0, 0, 0, 0, 0]), "big");
        assert_eq!(unpackbits(&packed, "big").shape(), &[8]);
        assert_eq!(delete(&a, &[1]).as_f32_vec().unwrap(), vec![1.0, 3.0]);
        assert_eq!(insert(&v1, 1, &array([9.0_f32])).as_f32_vec().unwrap(), vec![1.0, 9.0, 2.0]);
        let (frac, integ) = modf(&array([2.75_f32]));
        assert_eq!((frac.as_f32_vec().unwrap(), integ.as_f32_vec().unwrap()), (vec![0.75], vec![2.0]));
        let (mant, exp) = frexp(&array([8.0_f32]));
        assert_eq!((mant.as_f32_vec().unwrap(), exp.as_i32_vec().unwrap()), (vec![0.5], vec![4]));
        assert!(nextafter(&array([1.0_f32]), &array([2.0_f32])).as_f32_vec().unwrap()[0] > 1.0);
        assert!(spacing(&array([1.0_f32])).as_f32_vec().unwrap()[0] > 0.0);
        let grids = ix_(&[&v1, &a]);
        assert_eq!((grids[0].shape(), grids[1].shape()), (&[2, 1][..], &[1, 3][..]));
    }
