use super::*;

fn diff_param_bool(
    params: &JaxprParams,
    key: &str,
) -> Result<Option<bool>, CoreIrError> {
    crate::_src::lax::lax::param_bool(params, key).map_err(CoreIrError::Source)
}

/// `subset_by_index` option as stored by [`eigh_with_options`]/[`svd_with_options`].
fn diff_param_subset(params: &JaxprParams) -> Result<Option<(i64, i64)>, CoreIrError> {
    let Ok(guard) = params.read() else {
        return Err(CoreIrError::Source(source_type_error(
            "linalg differentiation parameters lock poisoned",
        )));
    };
    let Some(value) = guard.get("subset_by_index") else {
        return Ok(None);
    };
    let range = (&**value as &dyn std::any::Any)
        .downcast_ref::<Vec<i64>>()
        .filter(|range| range.len() == 2)
        .ok_or_else(|| {
            CoreIrError::Source(source_type_error(
                "subset_by_index must be a pair of integers",
            ))
        })?;
    Ok(Some((range[0], range[1])))
}

/// Source `_lu_jvp_inner` (differentiation of matrix functionals using a
/// triangular factorization), batched like the source's `api.vmap` loop.
fn lu_jvp_inner(
    parent: Option<&CoreIrValue>,
    lu_factor: &CoreIrValue,
    a_dot: &CoreIrValue,
    permutation: &CoreIrValue,
    provider: &dyn ad::AdProvider,
) -> Result<CoreIrValue, CoreIrError> {
    let shape = diff_shape(provider, a_dot)?;
    let rank = shape.len();
    if rank < 2 {
        return Err(CoreIrError::Source(source_value_error(
            "lu differentiation requires at least 2 dimensions",
        )));
    }
    let m = shape[rank - 2];
    let n = shape[rank - 1];
    let k = m.min(n);
    let dtype = diff_dtype(provider, a_dot)?;
    let zero = diff_scalar(0.0, dtype)?;

    // l = pad(_tril(lu[:, :k], -1), last) + eye(m)
    let lower = diff_slice_last_two(parent, lu_factor, (0, m), (0, k), provider)?;
    let lower = diff_tril(parent, &lower, -1, provider)?;
    let mut lower_padding = vec![(0isize, 0isize, 0isize); rank];
    lower_padding[rank - 1] = (0, (m - k) as isize, 0);
    let lower = diff_pad(parent, &lower, &zero, &lower_padding, provider)?;
    let eye_m = diff_eye(parent, dtype, m, provider)?;
    let l = diff_bind(parent, crate::_src::lax::lax::add_p(), &[lower, eye_m], provider)?;

    // u = pad(_triu(lu[:k, :]), second last) + pad(eye(n - k), ((k, 0, 0), (k, 0, 0)))
    let upper = diff_slice_last_two(parent, lu_factor, (0, k), (0, n), provider)?;
    let upper = diff_triu(parent, &upper, 0, provider)?;
    let mut upper_padding = vec![(0isize, 0isize, 0isize); rank];
    upper_padding[rank - 2] = (0, (n - k) as isize, 0);
    let upper = diff_pad(parent, &upper, &zero, &upper_padding, provider)?;
    let rest = diff_eye(parent, dtype, n - k, provider)?;
    let rest = diff_pad(
        parent,
        &rest,
        &zero,
        &[(k as isize, 0, 0), (k as isize, 0, 0)],
        provider,
    )?;
    let u = diff_bind(parent, crate::_src::lax::lax::add_p(), &[upper, rest], provider)?;

    let permuted = diff_take_rows(parent, a_dot, permutation, provider)?;
    let la = diff_triangular_solve(
        parent, &l, &permuted, true, true, false, false, true, provider,
    )?;
    let lau = diff_triangular_solve(parent, &u, &la, false, false, false, false, false, provider)?;
    let l_dot = diff_matmul(parent, &l, &diff_tril(parent, &lau, -1, provider)?, provider)?;
    let u_dot = diff_matmul(parent, &diff_triu(parent, &lau, 0, provider)?, &u, provider)?;
    diff_bind(parent, crate::_src::lax::lax::add_p(), &[l_dot, u_dot], provider)
}

/// Source `_lu_jvp_rule`.
pub(in crate::_src::lax::linalg) fn lu_jvp_rule() -> ad::JvpRule {
    Arc::new(
        |parent, primals, tangents, _params, provider| {
            let a = &primals[0];
            let a_dot = &tangents[0];
            let (lu_factor, pivots, permutation) = diff_lu(parent, a, provider)?;
            let lu_dot = lu_jvp_inner(parent, &lu_factor, a_dot, &permutation, provider)?;
            let primal = diff_pack(vec![lu_factor, pivots.clone(), permutation.clone()]);
            let tangent = diff_pack(vec![
                lu_dot,
                ad::p2tz_core(&pivots, provider)?,
                ad::p2tz_core(&permutation, provider)?,
            ]);
            Ok((primal, tangent))
        },
    )
}

/// Source `_eigh_jvp_rule`.
pub(in crate::_src::lax::linalg) fn eigh_jvp_rule() -> ad::JvpRule {
    Arc::new(|parent, primals, tangents, params, provider| {
        let a = &primals[0];
        let a_dot = &tangents[0];
        let shape = diff_shape(provider, a)?;
        let n = *shape.last().ok_or_else(|| {
            CoreIrError::Source(source_value_error(
                "eigh differentiation requires at least 1 dimension",
            ))
        })?;
        let subset = diff_param_subset(params)?;
        if !(subset.is_none() || subset == Some((0, n as i64))) {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::NotImplementedError,
                "Derivatives not defined for partial eigen decomposition.",
            )));
        }

        let symmetric = diff_symmetrize(parent, a, provider)?;
        let outputs = diff_bind_multi(
            parent,
            eigh_p(),
            &[symmetric],
            params.clone(),
            provider,
        )?;
        if outputs.len() != 2 {
            return Err(CoreIrError::Source(source_value_error(format!(
                "eigh returned {} results but two were expected",
                outputs.len()
            ))));
        }
        let v = outputs[0].clone();
        let w_real = outputs[1].clone();

        let a_dtype = diff_dtype(provider, a)?;
        // For complex numbers the eigenvalues need the full dtype of v, a.
        let w = diff_convert(parent, &w_real, a_dtype, provider)?;
        let eye_n = diff_eye(parent, a_dtype, n, provider)?;
        let w_rank = diff_shape(provider, &w)?.len();
        // w[..., np.newaxis, :] - w[..., np.newaxis]: delta_w[i, j] = w[j] - w[i].
        let w_rows = diff_expand_dims(parent, &w, w_rank - 1, provider)?;
        let w_columns = diff_expand_dims(parent, &w, w_rank, provider)?;
        let delta_w = diff_bind(
            parent,
            crate::_src::lax::lax::sub_p(),
            &[w_rows, w_columns],
            provider,
        )?;
        // Carefully build the reciprocal delta-eigenvalue matrix, avoiding NaNs.
        let one = diff_scalar(1.0, a_dtype)?;
        let shifted = diff_bind(
            parent,
            crate::_src::lax::lax::add_p(),
            &[delta_w, eye_n.clone()],
            provider,
        )?;
        let reciprocal = diff_bind(parent, crate::_src::lax::lax::div_p(), &[one, shifted], provider)?;
        let fmat = diff_bind(
            parent,
            crate::_src::lax::lax::sub_p(),
            &[reciprocal, eye_n],
            provider,
        )?;

        let vdag = diff_hermitian(parent, &v, provider)?;
        let vdag_adot = diff_matmul(parent, &vdag, a_dot, provider)?;
        let vdag_adot_v = diff_matmul(parent, &vdag_adot, &v, provider)?;
        let dv = diff_matmul(
            parent,
            &v,
            &diff_bind(
                parent,
                crate::_src::lax::lax::mul_p(),
                &[fmat, vdag_adot_v.clone()],
                provider,
            )?,
            provider,
        )?;
        let dw = diff_extract_diagonal(parent, &diff_real(parent, &vdag_adot_v, provider)?, provider)?;

        Ok((diff_pack(vec![v, w_real]), diff_pack(vec![dv, dw])))
    })
}

/// Source `_svd_jvp_rule`.
pub(in crate::_src::lax::linalg) fn svd_jvp_rule() -> ad::JvpRule {
    Arc::new(|parent, primals, tangents, params, provider| {
        let a = &primals[0];
        let a_dot = &tangents[0];
        let shape = diff_shape(provider, a)?;
        let rank = shape.len();
        if rank < 2 {
            return Err(CoreIrError::Source(source_value_error(
                "svd differentiation requires at least 2 dimensions",
            )));
        }
        let m = shape[rank - 2];
        let n = shape[rank - 1];
        let k = m.min(n);
        let full_matrices = diff_param_bool(params, "full_matrices")?.unwrap_or(true);
        let compute_uv = diff_param_bool(params, "compute_uv")?.unwrap_or(true);
        let subset = diff_param_subset(params)?;

        // The rule always works with the thin decomposition.
        let mut primal_params = indexmap::IndexMap::new();
        primal_params.insert("full_matrices".to_owned(), Arc::new(false) as CoreIrValue);
        primal_params.insert("compute_uv".to_owned(), Arc::new(true) as CoreIrValue);
        if let Some((start, stop)) = subset {
            primal_params.insert(
                "subset_by_index".to_owned(),
                Arc::new(vec![start, stop]) as CoreIrValue,
            );
        }
        let outputs = diff_bind_multi(
            parent,
            svd_p(),
            std::slice::from_ref(a),
            Arc::new(std::sync::RwLock::new(primal_params)),
            provider,
        )?;
        if outputs.len() != 3 {
            return Err(CoreIrError::Source(source_value_error(format!(
                "svd returned {} results but three were expected",
                outputs.len()
            ))));
        }
        let s = outputs[0].clone();
        let u = outputs[1].clone();
        let vt = outputs[2].clone();

        if compute_uv && full_matrices && m != n {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::NotImplementedError,
                "Singular value decomposition JVP not implemented for full matrices",
            )));
        }
        if compute_uv && !(subset.is_none() || subset == Some((0, k as i64))) {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::NotImplementedError,
                "Singular value decomposition JVP not implemented for subset_by_index with compute_uv=True",
            )));
        }

        let a_dtype = diff_dtype(provider, a)?;
        let ut = diff_hermitian(parent, &u, provider)?;
        let v = diff_hermitian(parent, &vt, provider)?;
        let s_rank = diff_shape(provider, &s)?.len();
        let s_dim = diff_expand_dims(parent, &s, s_rank - 1, provider)?;
        let ds_full = diff_matmul(
            parent,
            &diff_matmul(parent, &ut, a_dot, provider)?,
            &v,
            provider,
        )?;
        let ds = diff_extract_diagonal(parent, &diff_real(parent, &ds_full, provider)?, provider)?;

        if !compute_uv {
            return Ok((diff_pack(vec![s]), diff_pack(vec![ds])));
        }

        let s_columns = diff_transpose_last_two(parent, &s_dim, provider)?;
        let s_diffs = diff_bind(
            parent,
            crate::_src::lax::lax::mul_p(),
            &[
                diff_bind(
                    parent,
                    crate::_src::lax::lax::add_p(),
                    &[s_dim.clone(), s_columns.clone()],
                    provider,
                )?,
                diff_bind(
                    parent,
                    crate::_src::lax::lax::sub_p(),
                    &[s_dim.clone(), s_columns.clone()],
                    provider,
                )?,
            ],
            provider,
        )?;
        let s_dtype = diff_dtype(provider, &s)?;
        let k_s = diff_shape(provider, &s)?[s_rank - 1];
        let eye_k = diff_eye(parent, s_dtype, k_s, provider)?;
        let one = diff_scalar(1.0, s_dtype)?;
        let f = diff_bind(
            parent,
            crate::_src::lax::lax::sub_p(),
            &[
                diff_bind(
                    parent,
                    crate::_src::lax::lax::div_p(),
                    &[one, diff_bind(parent, crate::_src::lax::lax::add_p(), &[s_diffs, eye_k.clone()], provider)?],
                    provider,
                )?,
                eye_k,
            ],
            provider,
        )?;

        let dss = diff_bind(
            parent,
            crate::_src::lax::lax::mul_p(),
            &[diff_convert(parent, &s_dim, a_dtype, provider)?, ds_full.clone()],
            provider,
        )?;
        let sds = diff_bind(
            parent,
            crate::_src::lax::lax::mul_p(),
            &[diff_convert(parent, &s_columns, a_dtype, provider)?, ds_full.clone()],
            provider,
        )?;

        let zero_s = diff_scalar(0.0, s_dtype)?;
        let s_zeros = diff_convert(
            parent,
            &diff_bind(
                parent,
                crate::_src::lax::lax::eq_p(),
                &[s.clone(), zero_s],
                provider,
            )?,
            s_dtype,
            provider,
        )?;
        let s_inv = diff_bind(
            parent,
            crate::_src::lax::lax::sub_p(),
            &[
                diff_bind(
                    parent,
                    crate::_src::lax::lax::div_p(),
                    &[
                        diff_scalar(1.0, s_dtype)?,
                        diff_bind(
                            parent,
                            crate::_src::lax::lax::add_p(),
                            &[s.clone(), s_zeros.clone()],
                            provider,
                        )?,
                    ],
                    provider,
                )?,
                s_zeros,
            ],
            provider,
        )?;
        let s_inv_mat = diff_construct_diagonal(parent, &s_inv, provider)?;
        let half = diff_scalar(0.5, a_dtype)?;
        let dudv_diag = diff_bind(
            parent,
            crate::_src::lax::lax::mul_p(),
            &[
                diff_bind(
                    parent,
                    crate::_src::lax::lax::mul_p(),
                    &[
                        half,
                        diff_bind(
                            parent,
                            crate::_src::lax::lax::sub_p(),
                            &[
                                ds_full.clone(),
                                diff_hermitian(parent, &ds_full, provider)?,
                            ],
                            provider,
                        )?,
                    ],
                    provider,
                )?,
                diff_convert(parent, &s_inv_mat, a_dtype, provider)?,
            ],
            provider,
        )?;

        let f_cast = diff_convert(parent, &f, a_dtype, provider)?;
        let du = diff_matmul(
            parent,
            &u,
            &diff_bind(
                parent,
                crate::_src::lax::lax::add_p(),
                &[
                    diff_bind(
                        parent,
                        crate::_src::lax::lax::mul_p(),
                        &[
                            f_cast.clone(),
                            diff_bind(
                                parent,
                                crate::_src::lax::lax::add_p(),
                                &[
                                    dss.clone(),
                                    diff_hermitian(parent, &dss, provider)?,
                                ],
                                provider,
                            )?,
                        ],
                        provider,
                    )?,
                    dudv_diag,
                ],
                provider,
            )?,
            provider,
        )?;
        let dv = diff_matmul(
            parent,
            &v,
            &diff_bind(
                parent,
                crate::_src::lax::lax::mul_p(),
                &[
                    f_cast,
                    diff_bind(
                        parent,
                        crate::_src::lax::lax::add_p(),
                        &[sds.clone(), diff_hermitian(parent, &sds, provider)?],
                        provider,
                    )?,
                ],
                provider,
            )?,
            provider,
        )?;

        let mut du = du;
        let mut dv = dv;
        let s_dim_cast = diff_convert(parent, &s_dim, a_dtype, provider)?;
        if m > n {
            let dav = diff_matmul(parent, a_dot, &v, provider)?;
            let projected = diff_matmul(parent, &ut, &dav, provider)?;
            let projected = diff_matmul(parent, &u, &projected, provider)?;
            du = diff_bind(
                parent,
                crate::_src::lax::lax::add_p(),
                &[
                    du,
                    diff_bind(
                        parent,
                        crate::_src::lax::lax::div_p(),
                        &[diff_bind(parent, crate::_src::lax::lax::sub_p(), &[dav, projected], provider)?, s_dim_cast.clone()],
                        provider,
                    )?,
                ],
                provider,
            )?;
        }
        if n > m {
            let dahu = diff_matmul(
                parent,
                &diff_hermitian(parent, a_dot, provider)?,
                &u,
                provider,
            )?;
            let projected = diff_matmul(parent, &vt, &dahu, provider)?;
            let projected = diff_matmul(parent, &v, &projected, provider)?;
            dv = diff_bind(
                parent,
                crate::_src::lax::lax::add_p(),
                &[
                    dv,
                    diff_bind(
                        parent,
                        crate::_src::lax::lax::div_p(),
                        &[diff_bind(parent, crate::_src::lax::lax::sub_p(), &[dahu, projected], provider)?, s_dim_cast],
                        provider,
                    )?,
                ],
                provider,
            )?;
        }

        Ok((
            diff_pack(vec![s, u, vt]),
            diff_pack(vec![ds, du, diff_hermitian(parent, &dv, provider)?]),
        ))
    })
}

/// Parameters of `qr_p` (`pivoting`, `full_matrices`, `use_magma`).
fn qr_params(pivoting: bool, full_matrices: bool, use_magma: bool) -> JaxprParams {
    diff_params(vec![
        ("pivoting", Arc::new(pivoting) as CoreIrValue),
        ("full_matrices", Arc::new(full_matrices) as CoreIrValue),
        ("use_magma", Arc::new(use_magma) as CoreIrValue),
    ])
}

/// `qr_p.bind(x, pivoting=..., full_matrices=..., use_magma=...)`, returning
/// `(q, r)` and the column permutation when `pivoting`.
pub fn qr_prim(
    x: &CoreIrValue,
    pivoting: bool,
    full_matrices: bool,
    use_magma: bool,
) -> Result<Vec<CoreIrValue>, CoreIrError> {
    crate::_src::numpy::lax_numpy::apply_multi(
        qr_p(),
        std::slice::from_ref(x),
        qr_params(pivoting, full_matrices, use_magma),
    )
}

/// Source `_thin_qr_jvp` (JVP for `[..., m, n]` matrices with `m >= n`).
fn thin_qr_jvp(
    parent: Option<&CoreIrValue>,
    q: &CoreIrValue,
    r: &CoreIrValue,
    dx: &CoreIrValue,
    provider: &dyn ad::AdProvider,
) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
    // Right side solve by default.
    let dx_rinv =
        diff_triangular_solve(parent, r, dx, false, false, false, false, false, provider)?;
    let qt_dx_rinv = diff_matmul(
        parent,
        &diff_hermitian(parent, q, provider)?,
        &dx_rinv,
        provider,
    )?;
    let qt_lower = diff_tril(parent, &qt_dx_rinv, -1, provider)?;
    let mut do_ = diff_bind(
        parent,
        crate::_src::lax::lax::sub_p(),
        &[qt_lower.clone(), diff_hermitian(parent, &qt_lower, provider)?],
        provider,
    )?;

    // The following correction is necessary for complex inputs.
    let n = *diff_shape(provider, r)?.last().ok_or_else(|| {
        CoreIrError::Source(source_value_error("qr differentiation requires a matrix"))
    })?;
    let dtype = diff_dtype(provider, &qt_dx_rinv)?;
    let eye = diff_eye(parent, dtype, n, provider)?;
    let real_part = diff_convert(
        parent,
        &diff_real(parent, &qt_dx_rinv, provider)?,
        dtype,
        provider,
    )?;
    let correction = diff_bind(
        parent,
        crate::_src::lax::lax::mul_p(),
        &[
            eye,
            diff_bind(
                parent,
                crate::_src::lax::lax::sub_p(),
                &[qt_dx_rinv.clone(), real_part],
                provider,
            )?,
        ],
        provider,
    )?;
    do_ = diff_bind(parent, crate::_src::lax::lax::add_p(), &[do_, correction], provider)?;

    let dq = diff_bind(
        parent,
        crate::_src::lax::lax::add_p(),
        &[
            diff_matmul(
                parent,
                q,
                &diff_bind(
                    parent,
                    crate::_src::lax::lax::sub_p(),
                    &[do_.clone(), qt_dx_rinv.clone()],
                    provider,
                )?,
                provider,
            )?,
            dx_rinv,
        ],
        provider,
    )?;
    let dr = diff_matmul(
        parent,
        &diff_bind(
            parent,
            crate::_src::lax::lax::sub_p(),
            &[qt_dx_rinv, do_],
            provider,
        )?,
        r,
        provider,
    )?;
    Ok((dq, dr))
}

/// Source `qr_jvp_rule`.
pub(in crate::_src::lax::linalg) fn qr_jvp_rule() -> ad::JvpRule {
    Arc::new(|parent, primals, tangents, params, provider| {
        let x = &primals[0];
        let dx = &tangents[0];
        let pivoting = diff_param_bool(params, "pivoting")?.unwrap_or(false);
        let full_matrices = diff_param_bool(params, "full_matrices")?.unwrap_or(true);
        let outputs =
            diff_bind_multi(parent, qr_p(), std::slice::from_ref(x), params.clone(), provider)?;
        let q = outputs[0].clone();
        let r = outputs[1].clone();
        let p = outputs.get(2).cloned();
        if pivoting != p.is_some() {
            return Err(CoreIrError::Source(source_value_error(format!(
                "qr returned {} results for pivoting={pivoting}",
                outputs.len()
            ))));
        }

        let shape = diff_shape(provider, x)?;
        let rank = shape.len();
        if rank < 2 {
            return Err(CoreIrError::Source(source_value_error(
                "qr differentiation requires at least 2 dimensions",
            )));
        }
        let m = shape[rank - 2];
        let n = shape[rank - 1];
        let last_dim = rank - 1;

        let (x, dx) = if pivoting {
            let p = p.clone().expect("checked pivoting output");
            (
                diff_take_columns(parent, x, &p, provider)?,
                diff_take_columns(parent, dx, &p, provider)?,
            )
        } else {
            (x.clone(), dx.clone())
        };

        if m < n {
            // Wide matrix case: differentiate the square `X1 = Q R1` block and
            // propagate the unitary `Q` to `R2`.
            let x2 = diff_slice_last_two(parent, &x, (0, m), (m, n), provider)?;
            let dx1 = diff_slice_last_two(parent, &dx, (0, m), (0, m), provider)?;
            let dx2 = diff_slice_last_two(parent, &dx, (0, m), (m, n), provider)?;
            let r1 = diff_slice_last_two(parent, &r, (0, m), (0, m), provider)?;
            let (dq, dr1) = thin_qr_jvp(parent, &q, &r1, &dx1, provider)?;
            let dr2 = diff_bind(
                parent,
                crate::_src::lax::lax::add_p(),
                &[
                    diff_matmul(parent, &diff_hermitian(parent, &dq, provider)?, &x2, provider)?,
                    diff_matmul(parent, &diff_hermitian(parent, &q, provider)?, &dx2, provider)?,
                ],
                provider,
            )?;
            let dr = diff_concatenate(parent, &[dr1, dr2], last_dim, provider)?;
            return Ok(if pivoting {
                let p = p.expect("checked pivoting output");
                (
                    diff_pack(vec![q, r, p.clone()]),
                    diff_pack(vec![dq, dr, ad::p2tz_core(&p, provider)?]),
                )
            } else {
                (diff_pack(vec![q, r]), diff_pack(vec![dq, dr]))
            });
        }

        let q_mn = if full_matrices {
            diff_slice_last_two(parent, &q, (0, m), (0, n), provider)?
        } else {
            q.clone()
        };
        let r_nn = if full_matrices {
            diff_slice_last_two(parent, &r, (0, n), (0, n), provider)?
        } else {
            r.clone()
        };
        let (dq_mn, dr_nn) = thin_qr_jvp(parent, &q_mn, &r_nn, &dx, provider)?;

        let (dq, dr) = if !full_matrices || m == n {
            (dq_mn, dr_nn)
        } else {
            let q_nn = diff_slice_last_two(parent, &q_mn, (0, n), (0, n), provider)?;
            let q_pn = diff_slice_last_two(parent, &q_mn, (n, m), (0, n), provider)?;
            let q_mp = diff_slice_last_two(parent, &q, (0, m), (n, m), provider)?;
            let dq_nn = diff_slice_last_two(parent, &dq_mn, (0, n), (0, n), provider)?;
            let dq_pn = diff_slice_last_two(parent, &dq_mn, (n, m), (0, n), provider)?;

            // Eq 33: Z_pn = Q_pn @ (Q_nn - I)^{-1}, computed with a linear solve.
            let dtype = diff_dtype(provider, &q_nn)?;
            let identity = diff_eye(parent, dtype, n, provider)?;
            let q_nn_minus_i = diff_bind(
                parent,
                crate::_src::lax::lax::sub_p(),
                &[q_nn, identity],
                provider,
            )?;
            let z_pn_h = diff_solve(
                parent,
                &diff_hermitian(parent, &q_nn_minus_i, provider)?,
                &diff_hermitian(parent, &q_pn, provider)?,
                provider,
            )?;
            let z_pn = diff_hermitian(parent, &z_pn_h, provider)?;

            // Eq 32.
            let dq_mp = diff_bind(
                parent,
                crate::_src::lax::lax::sub_p(),
                &[
                    diff_matmul(parent, &dq_mn, &z_pn_h, provider)?,
                    diff_matmul(
                        parent,
                        &diff_bind(
                            parent,
                            crate::_src::lax::lax::add_p(),
                            &[
                                q_mn,
                                diff_matmul(parent, &q_mp, &z_pn, provider)?,
                            ],
                            provider,
                        )?,
                        &diff_hermitian(
                            parent,
                            &diff_bind(
                                parent,
                                crate::_src::lax::lax::sub_p(),
                                &[
                                    dq_pn,
                                    diff_matmul(parent, &z_pn, &dq_nn, provider)?,
                                ],
                                provider,
                            )?,
                            provider,
                        )?,
                        provider,
                    )?,
                ],
                provider,
            )?;
            let dq = diff_concatenate(parent, &[dq_mn, dq_mp], last_dim, provider)?;

            let dr_dtype = diff_dtype(provider, &dr_nn)?;
            let mut zeros_shape = diff_shape(provider, &dr_nn)?;
            let zeros_rank = zeros_shape.len();
            zeros_shape[zeros_rank - 2] = m - n;
            let zeros = diff_broadcast(
                parent,
                &diff_scalar(0.0, dr_dtype)?,
                &zeros_shape,
                &[],
                provider,
            )?;
            let dr = diff_concatenate(parent, &[dr_nn, zeros], rank - 2, provider)?;
            (dq, dr)
        };

        Ok(if pivoting {
            let p = p.expect("checked pivoting output");
            (
                diff_pack(vec![q, r, p.clone()]),
                diff_pack(vec![dq, dr, ad::p2tz_core(&p, provider)?]),
            )
        } else {
            (diff_pack(vec![q, r]), diff_pack(vec![dq, dr]))
        })
    })
}
