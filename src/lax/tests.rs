    use super::*;
    use crate::_src::ndarray_host::NdArrayStorage;
    use crate::{Array, numpy as jnp};

    fn f32s(a: &Array) -> Vec<f32> {
        a.as_f32_vec().expect("f32 data")
    }

    fn i32s(a: &Array) -> Vec<i32> {
        match a.to_host().unwrap().storage() {
            NdArrayStorage::I32(v) => v.clone(),
            other => panic!("expected i32 storage, got {other:?}"),
        }
    }

    fn bools(a: &Array) -> Vec<bool> {
        match a.to_host().unwrap().storage() {
            NdArrayStorage::Bool(v) => v.clone(),
            other => panic!("expected bool storage, got {other:?}"),
        }
    }

    #[test]
    fn array_and_core_arith_cmp_bitwise_select_clamp_pad() {
        let x = jnp::array([1.0f32, 4.0, 9.0]);
        let y = jnp::array([2.0f32, 2.0, 3.0]);
        assert_eq!(f32s(&add(&x, &y)), vec![3.0, 6.0, 12.0]);
        assert_eq!(f32s(&sub(&x, &y)), vec![-1.0, 2.0, 6.0]);
        assert_eq!(f32s(&mul(&x, &y)), vec![2.0, 8.0, 27.0]);
        assert_eq!(f32s(&div(&y, &jnp::array([2.0f32, 1.0, 3.0]))), vec![1.0, 2.0, 1.0]);
        assert_eq!(f32s(&rem(&x, &y)), vec![1.0, 0.0, 0.0]);
        assert_eq!(f32s(&pow(&y, &jnp::array([2.0f32, 3.0, 2.0]))), vec![4.0, 8.0, 9.0]);
        assert_eq!(f32s(&neg(&x)), vec![-1.0, -4.0, -9.0]);
        assert_eq!(f32s(&abs(&neg(&x))), vec![1.0, 4.0, 9.0]);
        assert!((f32s(&exp(&jnp::array([0.0f32])))[0] - 1.0).abs() < 1e-6);
        assert!((f32s(&log(&jnp::array([1.0f32])))[0]).abs() < 1e-6);
        assert!((f32s(&sin(&jnp::array([0.0f32])))[0]).abs() < 1e-6);
        assert!((f32s(&cos(&jnp::array([0.0f32])))[0] - 1.0).abs() < 1e-6);
        assert!((f32s(&tanh(&jnp::array([0.0f32])))[0]).abs() < 1e-6);
        assert_eq!(f32s(&sqrt(&x)), vec![1.0, 2.0, 3.0]);
        assert!((f32s(&rsqrt(&jnp::array([4.0f32])))[0] - 0.5).abs() < 1e-6);
        assert_eq!(f32s(&floor(&jnp::array([1.7f32, -1.2]))), vec![1.0, -2.0]);
        assert_eq!(f32s(&ceil(&jnp::array([1.2f32, -1.7]))), vec![2.0, -1.0]);
        assert_eq!(f32s(&sign(&jnp::array([-3.0f32, 0.0, 5.0]))), vec![-1.0, 0.0, 1.0]);
        assert_eq!(f32s(&max(&x, &y)), vec![2.0, 4.0, 9.0]);
        assert_eq!(f32s(&min(&x, &y)), vec![1.0, 2.0, 3.0]);

        assert_eq!(bools(&eq(&x, &y)), vec![false, false, false]);
        assert_eq!(bools(&ne(&x, &y)), vec![true, true, true]);
        assert_eq!(bools(&lt(&x, &y)), vec![true, false, false]);
        assert_eq!(bools(&le(&x, &y)), vec![true, false, false]);
        assert_eq!(bools(&gt(&x, &y)), vec![false, true, true]);
        assert_eq!(bools(&ge(&x, &y)), vec![false, true, true]);

        let a = jnp::array([6i32, 3]);
        let b = jnp::array([3i32, 5]);
        assert_eq!(i32s(&bitwise_and(&a, &b)), vec![2, 1]);
        assert_eq!(i32s(&bitwise_or(&a, &b)), vec![7, 7]);
        assert_eq!(i32s(&bitwise_xor(&a, &b)), vec![5, 6]);
        assert_eq!(i32s(&bitwise_not(&jnp::array([0i32, -1]))), vec![-1, 0]);

        let pred = gt(&x, &y);
        assert_eq!(f32s(&select(&pred, &x, &y)), vec![2.0, 4.0, 9.0]);
        assert_eq!(f32s(&clamp(&jnp::array(2.0f32), &x, &jnp::array(5.0f32))), vec![2.0, 4.0, 5.0]);
        assert_eq!(f32s(&pad(&jnp::array([1.0f32, 2.0]), &jnp::array(0.0f32), &[(1, 1, 0)])), vec![0.0, 1.0, 2.0, 0.0]);

        // Backwards compatibility for `&CoreIrValue` callers and fn-pointer coercion.
        let xc = x.to_core().unwrap();
        let yc = y.to_core().unwrap();
        let f: fn(&CoreIrValue, &CoreIrValue) -> Result<CoreIrValue, CoreIrError> = add;
        assert!(f(&xc, &yc).is_ok());
    }

    #[test]
    fn reductions_shape_slicing_dot_conv_gather_scatter_cast_ad() {
        let m = jnp::array([[1.0f32, 2.0, 3.0], [4.0, 5.0, 6.0]]);
        assert_eq!(f32s(&reduce_sum(&m, &[1])), vec![6.0, 15.0]);
        assert_eq!(f32s(&reduce_max(&m, &[0])), vec![4.0, 5.0, 6.0]);
        assert_eq!(f32s(&reduce_min(&m, &[0])), vec![1.0, 2.0, 3.0]);
        assert_eq!(f32s(&reduce_prod(&m, &[1])), vec![6.0, 120.0]);
        assert_eq!(i32s(&argmax(&m, 1, DType::Int32)), vec![2, 2]);
        assert_eq!(i32s(&argmin(&m, 0, DType::Int32)), vec![0, 0, 0]);

        let v = jnp::array([1.0f32, 3.0, 2.0, 4.0]);
        assert_eq!(f32s(&reduce_window_sum(&v, &[2], &[1], &[(0, 0)], None, None)), vec![4.0, 5.0, 6.0]);
        assert_eq!(f32s(&reduce_window_max(&v, &[2], &[1], &[(0, 0)], None, None)), vec![3.0, 3.0, 4.0]);
        assert_eq!(f32s(&reduce_window_min(&v, &[2], &[1], &[(0, 0)], None, None)), vec![1.0, 2.0, 2.0]);

        assert_eq!(reshape(&m, &[3, 2]).shape(), &[3, 2]);
        assert_eq!(transpose(&m, &[1, 0]).shape(), &[3, 2]);
        assert_eq!(broadcast_in_dim(&jnp::array([1.0f32, 2.0]), &[2, 2], &[1]).shape(), &[2, 2]);
        assert_eq!(squeeze(&reshape(&v, &[1, 4, 1]), &[0, 2]).shape(), &[4]);
        assert_eq!(f32s(&rev(&v, &[0])), vec![4.0, 2.0, 3.0, 1.0]);
        assert_eq!(f32s(&slice(&v, &[1], &[3], None)), vec![3.0, 2.0]);
        assert_eq!(f32s(&slice_in_dim(&v, Some(1), Some(-1), None, 0)), vec![3.0, 2.0]);
        assert_eq!(f32s(&dynamic_slice(&v, &[1isize], &[2])), vec![3.0, 2.0]);
        assert_eq!(f32s(&dynamic_slice(&v, &[&jnp::array(1i32)], &[2])), vec![3.0, 2.0]);
        assert_eq!(
            f32s(&dynamic_update_slice(&v, &jnp::array([9.0f32, 8.0]), &[1isize])),
            vec![1.0, 9.0, 8.0, 4.0]
        );
        assert_eq!(f32s(&concatenate(&[&v, &v], 0)).len(), 8);

        let a = jnp::array([[1.0f32, 2.0], [3.0, 4.0]]);
        let b = jnp::array([[5.0f32, 6.0], [7.0, 8.0]]);
        assert_eq!(f32s(&dot(&a, &b, None)), vec![19.0, 22.0, 43.0, 50.0]);
        let dims = ((vec![1], vec![0]), (vec![], vec![]));
        assert_eq!(f32s(&dot_general(&a, &b, &dims)), vec![19.0, 22.0, 43.0, 50.0]);

        let lhs = reshape(&jnp::array([1.0f32, 2.0, 3.0, 4.0]), &[1, 1, 4]);
        let rhs = reshape(&jnp::array([1.0f32, 1.0]), &[1, 1, 2]);
        let conv = conv_general_dilated(
            &lhs,
            &rhs,
            &[1],
            &PaddingSpec::Type(PaddingType::Valid),
            None,
            None,
            None,
            1,
            1,
            None,
        );
        assert_eq!(f32s(&conv), vec![3.0, 5.0, 7.0]);

        let idx = reshape(&jnp::array([2i32, 0]), &[2, 1]);
        let g = gather(
            &v,
            &idx,
            GatherDimensionNumbers {
                offset_dims: vec![],
                collapsed_slice_dims: vec![0],
                start_index_map: vec![0],
                ..Default::default()
            },
            &[1],
            GatherScatterMode::Clip,
        );
        assert_eq!(f32s(&g), vec![2.0, 1.0]);

        let sdims = ScatterDimensionNumbers {
            update_window_dims: vec![],
            inserted_window_dims: vec![0],
            scatter_dims_to_operand_dims: vec![0],
            ..Default::default()
        };
        let upd = jnp::array([10.0f32, 20.0]);
        assert_eq!(f32s(&scatter(&v, &idx, &upd, &sdims, GatherScatterMode::Clip)), vec![20.0, 3.0, 10.0, 4.0]);
        assert_eq!(f32s(&scatter_add(&v, &idx, &upd, &sdims, GatherScatterMode::Clip)), vec![21.0, 3.0, 12.0, 4.0]);

        assert_eq!(convert_element_type(&v, DType::Int32).dtype(), DType::Int32);
        assert_eq!(f32s(&stop_gradient(&v)), vec![1.0, 3.0, 2.0, 4.0]);

        // Verify `stop_gradient` zeros tangents under `grad`.
        let g = crate::grad(|x: &Array| mul(x, &stop_gradient(x)))(&jnp::array(3.0f32));
        assert!((f32s(&g)[0] - 3.0).abs() < 1e-5);
    }

    #[test]
    fn reduce_window_collectives_and_control_flow_array_wrappers() {
        let v = jnp::array([1.0f32, 3.0, 2.0, 4.0]);
        let zero = jnp::array(0.0f32);
        let rw = reduce_window(
            &v,
            &zero,
            &ReduceComputation::Add,
            &[2],
            Some(&[1]),
            &PaddingSpec::Explicit(&[(0, 0)]),
            None,
            None,
        );
        assert_eq!(f32s(&rw), vec![4.0, 5.0, 6.0]);
        let rw_vec = reduce_window(
            &[&v],
            &[&zero],
            &ReduceComputation::Add,
            &[2],
            Some(&[1]),
            &PaddingSpec::Explicit(&[(0, 0)]),
            None,
            None,
        );
        assert_eq!(f32s(&rw_vec[0]), vec![4.0, 5.0, 6.0]);
        // Backwards-compatible `&[CoreIrValue]` + fn-pointer coercion
        let rw_fn: fn(
            &[CoreIrValue],
            &[CoreIrValue],
            &ReduceComputation,
            &[usize],
            Option<&[usize]>,
            &PaddingSpec<'_>,
            Option<&[usize]>,
            Option<&[usize]>,
        ) -> Result<Vec<CoreIrValue>, CoreIrError> = reduce_window;
        let vc = v.to_core().unwrap();
        let zc = zero.to_core().unwrap();
        assert!(
            rw_fn(
                &[vc],
                &[zc],
                &ReduceComputation::Add,
                &[2],
                Some(&[1]),
                &PaddingSpec::Explicit(&[(0, 0)]),
                None,
                None,
            )
            .is_ok()
        );

        // Collectives: psum, pmean, pmax, pmin
        let sizes = AxisSizes::new().with("i", 4);
        let m = jnp::array([[1.0f32, 4.0], [3.0, 2.0]]);
        assert_eq!(f32s(&psum(&jnp::array([1.0f32, 2.0]), &[AxisName::named("i")], None, &sizes)), vec![4.0, 8.0]);
        assert_eq!(f32s(&pmean(&jnp::array([2.0f32, 6.0]), &[AxisName::named("i")], None, &sizes)), vec![2.0, 6.0]);
        assert_eq!(f32s(&pmax(&m, &[AxisName::Positional(0)], None)), vec![3.0, 4.0]);
        assert_eq!(f32s(&pmin(&m, &[AxisName::Positional(1)], None)), vec![1.0, 2.0]);
        let psum_fn: fn(
            &CoreIrValue,
            &[AxisName],
            Option<&[Vec<usize>]>,
            &AxisSizes,
        ) -> Result<CoreIrValue, CoreIrError> = psum;
        assert!(psum_fn(&m.to_core().unwrap(), &[AxisName::Positional(0)], None, &AxisSizes::new()).is_ok());

        // cond_array (bool, concrete scalar Array, and traced predicate under grad)
        let x = jnp::array(3.0f32);
        assert_eq!(f32s(&cond_array(true, |a| a + 2.0f32, |a| a - 2.0f32, &x)), vec![5.0]);
        assert_eq!(f32s(&cond_array(&jnp::array(false), |a| a + 2.0f32, |a| a - 2.0f32, &x)), vec![1.0]);
        let g = crate::grad(|a: &Array| {
            cond_array(gt(a, &jnp::array(0.0f32)), |z| z * z, |z| z * 3.0f32, a)
        })(&jnp::array(4.0f32));
        assert!((f32s(&g)[0] - 8.0).abs() < 1e-5);

        // while_loop_array (both Array-returning and bool-returning cond_fun)
        let limit = jnp::array(5.0f32);
        let out = while_loop_array(|a| lt(a, &limit), |a| a + 1.0f32, &jnp::array(1.0f32));
        assert_eq!(f32s(&out), vec![5.0]);
        let out2 = while_loop_array(
            |a| a.as_f32_vec().unwrap()[0] < 4.0,
            |a| a + 1.0f32,
            &jnp::array(0.0f32),
        );
        assert_eq!(f32s(&out2), vec![4.0]);

        // Generic jaxpr-level `cond` and `while_loop` accept `&Array` and `&[CoreIrValue]`
        let inc = crate::make_jaxpr_array(|xs| &xs[0] + 1.0f32, &[&x]).unwrap();
        let dbl = crate::make_jaxpr_array(|xs| &xs[0] * 2.0f32, &[&x]).unwrap();
        assert_eq!(f32s(&cond(0, &x, &[inc.clone(), dbl.clone()])), vec![4.0]);
        assert_eq!(f32s(&cond(1, &x, &[inc.clone(), dbl])), vec![6.0]);
        let cond_j = crate::make_jaxpr_array(|xs| lt(&xs[0], &limit), &[&x]).unwrap();
        assert_eq!(f32s(&while_loop(&cond_j, &inc, 0, 0, &jnp::array(1.0f32))), vec![5.0]);
        let cond_fn: fn(usize, &[CoreIrValue], &[Jaxpr]) -> Result<Vec<CoreIrValue>, CoreIrError> =
            cond;
        let while_fn: fn(
            &Jaxpr,
            &Jaxpr,
            usize,
            usize,
            &[CoreIrValue],
        ) -> Result<Vec<CoreIrValue>, CoreIrError> = while_loop;
        assert!(cond_fn(0, &[x.to_core().unwrap()], &[inc.clone()]).is_ok());
        assert!(while_fn(&cond_j, &inc, 0, 0, &[jnp::array(5.0f32).to_core().unwrap()]).is_ok());
    }

    #[test]
    fn control_flow_switch_scan_fori_loop_and_map() {
        // switch with integer index and scalar Array index (including clamping)
        let x = jnp::array([1.0f32, 2.0]);
        let branches: [fn(&Array) -> Array; 3] = [
            |a| a + 1.0f32,
            |a| a * 2.0f32,
            |a| a * 10.0f32,
        ];
        assert_eq!(f32s(&switch(0, &branches, &x).unwrap()), vec![2.0, 3.0]);
        assert_eq!(f32s(&switch(1isize, &branches, &x).unwrap()), vec![2.0, 4.0]);
        assert_eq!(f32s(&switch(99, &branches, &x).unwrap()), vec![10.0, 20.0]);
        assert_eq!(f32s(&switch(&jnp::array(1i32), &branches, &x).unwrap()), vec![2.0, 4.0]);

        // fori_loop on Array and generic i32
        let sum_arr = fori_loop(0, 5, |i, acc: Array| &acc + (i as f32), jnp::array(0.0f32));
        assert_eq!(f32s(&sum_arr), vec![10.0]);
        let sum_int = fori_loop(1, 5, |i, acc: i32| acc + i as i32, 0);
        assert_eq!(sum_int, 10);

        // scan on Array (1D and 2D) and generic IntoIterator
        let xs = jnp::array([1.0f32, 2.0, 3.0, 4.0]);
        let (carry, ys) = scan(
            |c: Array, x: Array| {
                let next = &c + &x;
                (next.clone(), next)
            },
            jnp::array(0.0f32),
            &xs,
        );
        assert_eq!(f32s(&carry), vec![10.0]);
        assert_eq!(ys.shape(), &[4]);
        assert_eq!(f32s(&ys), vec![1.0, 3.0, 6.0, 10.0]);

        let (c_gen, ys_gen) = scan(|c: i32, v: i32| (c + v, c + v), 0, [1, 2, 3]);
        assert_eq!((c_gen, ys_gen), (6, vec![1, 3, 6]));

        // map over 1D and 2D arrays + grad through map
        let mapped = map(|elem| elem * elem + 1.0f32, &xs);
        assert_eq!(mapped.shape(), &[4]);
        assert_eq!(f32s(&mapped), vec![2.0, 5.0, 10.0, 17.0]);
        let mat = jnp::array([[1.0f32, 2.0], [3.0, 4.0], [5.0, 6.0]]);
        let row_sums = map(|row| reduce_sum(row, &[0]), &mat);
        assert_eq!(row_sums.shape(), &[3]);
        assert_eq!(f32s(&row_sums), vec![3.0, 7.0, 11.0]);
        let empty_xs = empty_array(&[0, 2], DType::Float32);
        assert_eq!(map(|row| reduce_sum(row, &[0]), &empty_xs).shape(), &[0]);
    }

    #[test]
    fn reduce_conv_broadcast_bitcast_batch_matmul_conv_transpose_scatter_extrema() {
        // reduce with &ReduceComputation, lax_reference::ReduceComputation, and closure
        let m = jnp::array([[1.0f32, 2.0, 3.0], [4.0, 5.0, 6.0]]);
        assert_eq!(
            f32s(&reduce(&m, &jnp::array(10.0f32), &ReduceComputation::Add, &[1])),
            vec![16.0, 25.0]
        );
        assert_eq!(
            f32s(&reduce(&m, &jnp::array(5.0f32), &ReduceComputation::Max, &[0])),
            vec![5.0, 5.0, 6.0]
        );
        assert_eq!(
            f32s(&reduce(
                &m,
                &jnp::array(2.0f32),
                crate::_src::lax_reference::ReduceComputation::Mul,
                &[1]
            )),
            vec![12.0, 240.0]
        );
        assert_eq!(
            f32s(&reduce(&m, &jnp::array(1.0f32), |a: &Array, b: &Array| a * b, &[1])),
            vec![6.0, 120.0]
        );

        // broadcast
        let v = jnp::array([1.0f32, 2.0, 3.0]);
        let bc = broadcast(&v, &[2]);
        assert_eq!(bc.shape(), &[2, 3]);
        assert_eq!(f32s(&bc), vec![1.0, 2.0, 3.0, 1.0, 2.0, 3.0]);

        // bitcast_convert_type
        let f_arr = jnp::array([1.0f32, -2.0]);
        let bits = bitcast_convert_type(&f_arr, DType::Int32);
        assert_eq!(i32s(&bits), vec![1.0f32.to_bits() as i32, (-2.0f32).to_bits() as i32]);
        let back = bitcast_convert_type(&bits, DType::Float32);
        assert_eq!(f32s(&back), vec![1.0, -2.0]);

        // conv
        let lhs = reshape(&jnp::array([1.0f32, 2.0, 3.0, 4.0]), &[1, 1, 4]);
        let rhs = reshape(&jnp::array([1.0f32, 2.0]), &[1, 1, 2]);
        let c = conv(&lhs, &rhs, &[1], &PaddingSpec::Type(PaddingType::Valid));
        assert_eq!(c.shape(), &[1, 1, 3]);
        assert_eq!(f32s(&c), vec![5.0, 8.0, 11.0]);

        // conv_transpose + adjoint identity <conv(x, k), y> == <x, conv_transpose(y, k, transpose_kernel=true)>
        let x_ct = reshape(&jnp::array([1.0f32, 2.0, 3.0, 4.0, 5.0]), &[1, 1, 5]);
        let k_ct = reshape(&jnp::array([1.0f32, -2.0, 3.0]), &[1, 1, 3]);
        let fwd = conv(&x_ct, &k_ct, &[2], &PaddingSpec::Type(PaddingType::Valid));
        assert_eq!(fwd.shape(), &[1, 1, 2]);
        let y_ct = reshape(&jnp::array([7.0f32, -3.0]), &[1, 1, 2]);
        let adj = conv_transpose(
            &y_ct,
            &k_ct,
            &[2],
            &PaddingSpec::Type(PaddingType::Valid),
            None,
            None,
            true,
        );
        assert_eq!(adj.shape(), x_ct.shape());
        let lhs_inner = f32s(&reduce_sum(&mul(&fwd, &y_ct), &[0, 1, 2]))[0];
        let rhs_inner = f32s(&reduce_sum(&mul(&x_ct, &adj), &[0, 1, 2]))[0];
        assert!((lhs_inner - rhs_inner).abs() < 1e-5, "{lhs_inner} vs {rhs_inner}");
        let same_ct = conv_transpose(
            &y_ct,
            &k_ct,
            &[2],
            &PaddingSpec::Type(PaddingType::Same),
            None,
            None,
            false,
        );
        assert_eq!(same_ct.shape(), &[1, 1, 4]);

        // batch_matmul (3D batched)
        let a = reshape(&jnp::array([1.0f32, 2.0, 3.0, 4.0, 2.0, 0.0, 0.0, 2.0]), &[2, 2, 2]);
        let b = reshape(&jnp::array([1.0f32, 0.0, 0.0, 1.0, 5.0, 6.0, 7.0, 8.0]), &[2, 2, 2]);
        let bm = batch_matmul(&a, &b);
        assert_eq!(bm.shape(), &[2, 2, 2]);
        assert_eq!(f32s(&bm), vec![1.0, 2.0, 3.0, 4.0, 10.0, 12.0, 14.0, 16.0]);

        // scatter_min & scatter_max (including duplicate indices!)
        let op = jnp::array([10.0f32, 10.0, 10.0, 10.0]);
        let idx = reshape(&jnp::array([1i32, 1, 3]), &[3, 1]);
        let upd = jnp::array([2.0f32, 5.0, 15.0]);
        let sdims = ScatterDimensionNumbers {
            update_window_dims: vec![],
            inserted_window_dims: vec![0],
            scatter_dims_to_operand_dims: vec![0],
            ..Default::default()
        };
        assert_eq!(
            f32s(&scatter_min(&op, &idx, &upd, &sdims, GatherScatterMode::Clip)),
            vec![10.0, 2.0, 10.0, 10.0]
        );
        assert_eq!(
            f32s(&scatter_max(&op, &idx, &upd, &sdims, GatherScatterMode::Clip)),
            vec![10.0, 10.0, 10.0, 15.0]
        );
    }

    #[test]
    fn wrapped_tail_ops_and_core_compat() {
        // empty_array / iota_array + legacy empty / iota
        let e = empty_array(&[2, 3], DType::Float32);
        assert_eq!(e.shape(), &[2, 3]);
        assert!(empty(&[2, 3], DType::Float32).is_ok());

        let io = iota_array(DType::Int32, &[2, 3], 1);
        assert_eq!(i32s(&io), vec![0, 1, 2, 0, 1, 2]);
        assert!(iota(DType::Int32, &[3], 0).is_ok());

        // fft / fft_from_str on Array & fn-pointer coercion
        let sig = jnp::array([1.0f32, 0.0, -1.0, 0.0]);
        let spec = fft(&sig, FftType::RFFT, &[4]);
        assert_eq!(spec.shape(), &[3]);
        let rec = fft_from_str(&spec, "irfft", &[4]);
        assert_eq!(rec.shape(), &[4]);
        let rec_v = f32s(&rec);
        for (a, b) in rec_v.iter().zip([1.0f32, 0.0, -1.0, 0.0]) {
            assert!((a - b).abs() < 1e-5);
        }
        let fft_fn: fn(&CoreIrValue, FftType, &[usize]) -> Result<CoreIrValue, CoreIrError> = fft;
        assert!(fft_fn(&sig.to_core().unwrap(), FftType::RFFT, &[4]).is_ok());

        // sort & sort_key_val on Array & CoreIrValue
        let unsorted = jnp::array([3.0f32, 1.0, 2.0]);
        assert_eq!(f32s(&sort(&unsorted, -1, true, 1)), vec![1.0, 2.0, 3.0]);
        let vals = jnp::array([30.0f32, 10.0, 20.0]);
        let (sk, sv) = sort_key_val(&unsorted, &vals, -1, true);
        assert_eq!(f32s(&sk), vec![1.0, 2.0, 3.0]);
        assert_eq!(f32s(&sv), vec![10.0, 20.0, 30.0]);
        let sort_fn: fn(&[CoreIrValue], isize, bool, usize) -> Result<Vec<CoreIrValue>, CoreIrError> =
            sort;
        let skv_fn: fn(
            &CoreIrValue,
            &CoreIrValue,
            isize,
            bool,
        ) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> = sort_key_val;
        assert!(sort_fn(&[unsorted.to_core().unwrap()], -1, true, 1).is_ok());
        assert!(skv_fn(&unsorted.to_core().unwrap(), &vals.to_core().unwrap(), -1, true).is_ok());

        // conv_general_dilated_patches & conv_general_dilated_local on Array
        let lhs = reshape(&jnp::array([1.0f32, 2.0, 3.0]), &[1, 1, 3]);
        let patches = conv_general_dilated_patches(
            &lhs,
            &[2],
            &[1],
            &PaddingSpec::Type(PaddingType::Valid),
            None,
            None,
            None,
            None,
            None,
        );
        assert_eq!(patches.shape(), &[1, 2, 2]);
        let rhs_local = reshape(&jnp::array([1.0f32, 1.0, 2.0, 2.0]), &[1, 2, 2]);
        let local = conv_general_dilated_local(
            &lhs,
            &rhs_local,
            &[1],
            &PaddingSpec::Type(PaddingType::Valid),
            &[2],
            None,
            None,
            None,
            None,
        );
        assert_eq!(local.shape(), &[1, 1, 2]);

        // pxor on Array (empty axes identity) & fn-pointer coercion
        let bits = jnp::array([1i32, 2, 3]);
        assert_eq!(i32s(&pxor(&bits, &[], None)), vec![1, 2, 3]);
        let pxor_fn: fn(
            &CoreIrValue,
            &[AxisName],
            Option<&[Vec<usize>]>,
        ) -> Result<CoreIrValue, CoreIrError> = pxor;
        assert!(pxor_fn(&bits.to_core().unwrap(), &[], None).is_ok());

        // scaled_dot fn-pointer coercion (host execution stops at bfloat16 boundary)
        let sd_fn: fn(
            &CoreIrValue,
            &CoreIrValue,
            Option<&CoreIrValue>,
            Option<&CoreIrValue>,
            Option<&DotDimensionNumbers>,
            Option<DType>,
        ) -> Result<CoreIrValue, CoreIrError> = scaled_dot;
        let mat = reshape(&jnp::array([1.0f32, 2.0, 3.0, 4.0]), &[2, 2]);
        assert!(sd_fn(&mat.to_core().unwrap(), &mat.to_core().unwrap(), None, None, None, None).is_err());
    }
