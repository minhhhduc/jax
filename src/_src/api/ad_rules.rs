//! Standard AD primitive rules.

use super::*;
use crate::_src::core::TraceOwner;

/// JAX lax._unbroadcast, the transpose of implicit elementwise broadcasting.
fn unbroadcast(
    primal: &CoreIrValue,
    ct: CoreIrValue,
    provider: &dyn AdProvider,
) -> Result<CoreIrValue, CoreIrError> {
    let aval = if let Some(up) = primal.downcast_ref::<UndefinedPrimal>() {
        up.aval.clone()
    } else if let Some(acc) = primal.downcast_ref::<ad::GradAccum>() {
        acc.aval()
    } else {
        ad::typeof_core(provider, primal)?.to_ct_aval()?
    };
    let target = core::aval_shape(&aval)?;
    let shape = core::aval_shape(&ad::typeof_core(provider, &ct)?)?;
    if shape == target {
        return Ok(ct);
    }
    if !target.is_empty() && (target.len() != shape.len()
        || target.iter().zip(&shape).any(|(&a, &b)| a != 1 && a != b))
    {
        return Err(value_error(format!("cannot unbroadcast {shape:?} to {target:?}")));
    }
    let axes: Vec<_> = (0..shape.len()).filter(|&i| target.get(i) != Some(&shape[i])).collect();
    let sum = provider.eval_primitive(
        lax::reduce_sum_p(), &[ct], &make_params(vec![("axes", usizes_param(&axes))]),
    )?;
    if target.is_empty() {
        return Ok(sum);
    }
    provider.eval_primitive(
        lax::reshape_p(), &[sum], &make_params(vec![("new_sizes", usizes_param(&target))]),
    )
}

pub(super) fn register_standard_ad_rules() {
    let empty_params = JaxprParams::default();

    // Linear arithmetic: add, sub, neg
    ad::deflinear2(
        &lax::add_p().as_primitive().expect("add"),
        Arc::new(|ct, primals, _params, provider| {
            Ok(vec![
                Some(unbroadcast(&primals[0], ct.clone(), provider)?),
                Some(unbroadcast(&primals[1], ct, provider)?),
            ])
        }),
    );
    ad::deflinear2(
        &lax::sub_p().as_primitive().expect("sub"),
        Arc::new(|ct, primals, _params, provider| {
            let neg_ct = provider.eval_primitive(
                lax::neg_p(),
                std::slice::from_ref(&ct),
                &JaxprParams::default(),
            )?;
            Ok(vec![
                Some(unbroadcast(&primals[0], ct, provider)?),
                Some(unbroadcast(&primals[1], neg_ct, provider)?),
            ])
        }),
    );
    ad::deflinear2(
        &lax::neg_p().as_primitive().expect("neg"),
        Arc::new(|ct, _primals, _params, provider| {
            let neg_ct = provider.eval_primitive(
                lax::neg_p(),
                std::slice::from_ref(&ct),
                &JaxprParams::default(),
            )?;
            Ok(vec![Some(neg_ct)])
        }),
    );

    // Source _mul_transpose_left and _mul_transpose_right.
    ad::defbilinear(
        &lax::mul_p().as_primitive().expect("mul"),
        Arc::new(|ct, x, y, _params, provider| {
            let g = provider.eval_primitive(lax::mul_p(), &[ct, y.clone()], &JaxprParams::default())?;
            unbroadcast(x, g, provider)
        }),
        Arc::new(|ct, x, y, _params, provider| {
            let g = provider.eval_primitive(lax::mul_p(), &[x.clone(), ct], &JaxprParams::default())?;
            unbroadcast(y, g, provider)
        }),
    );

    // Division: div
    let div_prim = lax::div_p().as_primitive().expect("div");
    ad::register_jvp(
        &div_prim,
        Arc::new(|parent, primals, tangents, _params, provider| {
            let x = &primals[0];
            let y = &primals[1];
            let dx = &tangents[0];
            let dy = &tangents[1];
            let out = ad::bind_primitive_with_parent(
                parent,
                lax::div_p(),
                &[Arc::clone(x), Arc::clone(y)],
                &JaxprParams::default(),
                provider,
            )?;
            let t_x = if ad::is_zero(dx) {
                None
            } else {
                Some(ad::bind_primitive_with_parent(
                    parent,
                    lax::div_p(),
                    &[Arc::clone(dx), Arc::clone(y)],
                    &JaxprParams::default(),
                    provider,
                )?)
            };
            let t_y = if ad::is_zero(dy) {
                None
            } else {
                let prod = ad::bind_primitive_with_parent(
                    parent,
                    lax::mul_p(),
                    &[Arc::clone(&out), Arc::clone(dy)],
                    &JaxprParams::default(),
                    provider,
                )?;
                let quot = ad::bind_primitive_with_parent(
                    parent,
                    lax::div_p(),
                    &[prod, Arc::clone(y)],
                    &JaxprParams::default(),
                    provider,
                )?;
                Some(ad::bind_primitive_with_parent(
                    parent,
                    lax::neg_p(),
                    &[quot],
                    &JaxprParams::default(),
                    provider,
                )?)
            };
            let tangent = match (t_x, t_y) {
                (None, None) => ad::p2tz_core(&out, provider)?,
                (Some(a), None) | (None, Some(a)) => a,
                (Some(a), Some(b)) => ad::bind_primitive_with_parent(
                    parent,
                    lax::add_p(),
                    &[a, b],
                    &JaxprParams::default(),
                    provider,
                )?,
            };
            Ok((out, tangent))
        }),
    );
    ad::register_transpose(
        &div_prim,
        Arc::new(|ct, primals, _params, provider| {
            if ad::is_undefined_primal(&primals[0]) && !ad::is_undefined_primal(&primals[1]) {
                if ad::is_zero(&ct) {
                    let up = (&*primals[0] as &dyn Any)
                        .downcast_ref::<UndefinedPrimal>()
                        .expect("checked undefined primal");
                    return Ok(vec![Some(Arc::new(Zero::new(up.aval.to_ct_aval()?))), None]);
                }
                let out = provider.eval_primitive(
                    lax::div_p(),
                    &[ct, Arc::clone(&primals[1])],
                    &JaxprParams::default(),
                )?;
                Ok(vec![Some(unbroadcast(&primals[0], out, provider)?), None])
            } else {
                Err(type_error(
                    "div transpose only defined for linear numerator argument",
                ))
            }
        }),
    );

    // Unary elementwise ops: exp, log, sin, cos, tanh, sqrt, square, abs, sign
    ad::defjvp2(
        &lax::exp_p().as_primitive().expect("exp"),
        vec![Some(Arc::new(|parent, g, ans, _primals, _params, provider| {
            ad::bind_primitive_with_parent(
                parent,
                lax::mul_p(),
                &[g, Arc::clone(ans)],
                &JaxprParams::default(),
                provider,
            )
        }))],
    );
    ad::defjvp(
        &lax::log_p().as_primitive().expect("log"),
        vec![Some(Arc::new(|parent, g, primals, _params, provider| {
            ad::bind_primitive_with_parent(
                parent,
                lax::div_p(),
                &[g, Arc::clone(&primals[0])],
                &JaxprParams::default(),
                provider,
            )
        }))],
    );
    ad::defjvp(
        &lax::sin_p().as_primitive().expect("sin"),
        vec![Some(Arc::new(|parent, g, primals, _params, provider| {
            let c = ad::bind_primitive_with_parent(
                parent,
                lax::cos_p(),
                &[Arc::clone(&primals[0])],
                &JaxprParams::default(),
                provider,
            )?;
            ad::bind_primitive_with_parent(
                parent,
                lax::mul_p(),
                &[g, c],
                &JaxprParams::default(),
                provider,
            )
        }))],
    );
    ad::defjvp(
        &lax::cos_p().as_primitive().expect("cos"),
        vec![Some(Arc::new(|parent, g, primals, _params, provider| {
            let s = ad::bind_primitive_with_parent(
                parent,
                lax::sin_p(),
                &[Arc::clone(&primals[0])],
                &JaxprParams::default(),
                provider,
            )?;
            let ns = ad::bind_primitive_with_parent(
                parent,
                lax::neg_p(),
                &[s],
                &JaxprParams::default(),
                provider,
            )?;
            ad::bind_primitive_with_parent(
                parent,
                lax::mul_p(),
                &[g, ns],
                &JaxprParams::default(),
                provider,
            )
        }))],
    );
    ad::defjvp2(
        &lax::tanh_p().as_primitive().expect("tanh"),
        vec![Some(Arc::new(|parent, g, ans, _primals, _params, provider| {
            let one = scalar_like_value(parent, ans, 1.0, provider)?;
            let sq = ad::bind_primitive_with_parent(
                parent,
                lax::mul_p(),
                &[Arc::clone(ans), Arc::clone(ans)],
                &JaxprParams::default(),
                provider,
            )?;
            let diff = ad::bind_primitive_with_parent(
                parent,
                lax::sub_p(),
                &[one, sq],
                &JaxprParams::default(),
                provider,
            )?;
            ad::bind_primitive_with_parent(
                parent,
                lax::mul_p(),
                &[g, diff],
                &JaxprParams::default(),
                provider,
            )
        }))],
    );
    ad::defjvp2(
        &lax::sqrt_p().as_primitive().expect("sqrt"),
        vec![Some(Arc::new(|parent, g, ans, _primals, _params, provider| {
            let two = scalar_like_value(parent, ans, 2.0, provider)?;
            let denom = ad::bind_primitive_with_parent(
                parent,
                lax::mul_p(),
                &[two, Arc::clone(ans)],
                &JaxprParams::default(),
                provider,
            )?;
            ad::bind_primitive_with_parent(
                parent,
                lax::div_p(),
                &[g, denom],
                &JaxprParams::default(),
                provider,
            )
        }))],
    );
    ad::defjvp(
        &lax::square_p().as_primitive().expect("square"),
        vec![Some(Arc::new(|parent, g, primals, _params, provider| {
            let two = scalar_like_value(parent, &primals[0], 2.0, provider)?;
            let two_x = ad::bind_primitive_with_parent(
                parent,
                lax::mul_p(),
                &[two, Arc::clone(&primals[0])],
                &JaxprParams::default(),
                provider,
            )?;
            ad::bind_primitive_with_parent(
                parent,
                lax::mul_p(),
                &[g, two_x],
                &JaxprParams::default(),
                provider,
            )
        }))],
    );
    ad::defjvp(
        &lax::abs_p().as_primitive().expect("abs"),
        vec![Some(Arc::new(|parent, g, primals, _params, provider| {
            // Upstream lax._abs_jvp (real): select_n(x >= 0, -g, g) so d|0| = +1.
            let zero = scalar_like_value(parent, &primals[0], 0.0, provider)?;
            let ge = ad::bind_primitive_with_parent(
                parent,
                lax::ge_p(),
                &[Arc::clone(&primals[0]), zero],
                &JaxprParams::default(),
                provider,
            )?;
            let neg_g = ad::bind_primitive_with_parent(
                parent,
                lax::neg_p(),
                std::slice::from_ref(&g),
                &JaxprParams::default(),
                provider,
            )?;
            ad::bind_primitive_with_parent(
                parent,
                lax::select_p(),
                &[ge, neg_g, g],
                &JaxprParams::default(),
                provider,
            )
        }))],
    );
    ad::defjvp(
        &lax::relu_p().as_primitive().expect("relu"),
        vec![Some(Arc::new(|parent, g, primals, _params, provider| {
            // Upstream `jax/_src/nn/functions.py:105`: select(x > 0, g, 0).
            let zero = scalar_like_value(parent, &primals[0], 0.0, provider)?;
            let gt = ad::bind_primitive_with_parent(
                parent,
                lax::gt_p(),
                &[Arc::clone(&primals[0]), Arc::clone(&zero)],
                &JaxprParams::default(),
                provider,
            )?;
            let zero_g = scalar_like_value(parent, &g, 0.0, provider)?;
            ad::bind_primitive_with_parent(
                parent,
                lax::select_p(),
                &[gt, zero_g, g],
                &JaxprParams::default(),
                provider,
            )
        }))],
    );
    ad::defjvp_zero(&lax::sign_p().as_primitive().expect("sign"));
    ad::defjvp_zero(ad_util::stop_gradient_p());
    // `jax/_src/lax/lax.py:5016`: `ad.defjvp_zero(floor_p)`.
    ad::defjvp_zero(&lax::floor_p().as_primitive().expect("floor"));

    // Non-differentiable comparison and bitwise primitives
    for prim in [
        lax::eq_p(),
        lax::ne_p(),
        lax::lt_p(),
        lax::le_p(),
        lax::gt_p(),
        lax::ge_p(),
        lax::and_p(),
        lax::or_p(),
        lax::xor_p(),
    ] {
        ad::defjvp_zero(&prim.as_primitive().expect("cmp/bitwise prim"));
    }

    // max / min JVP matching upstream `jax/_src/lax/lax.py:6259-6270,12038-12045`
    // (`_balanced_cmp`: 1.0 if a > b, 0.5 if a == b, 0.0 if a < b or NaN).
    for (prim, is_max) in [(lax::max_p(), true), (lax::min_p(), false)] {
        ad::register_jvp(
            &prim.as_primitive().expect("max/min prim"),
            Arc::new(move |parent, primals, tangents, _params, provider| {
                let x = &primals[0];
                let y = &primals[1];
                let dx = &tangents[0];
                let dy = &tangents[1];
                let op = if is_max { lax::max_p() } else { lax::min_p() };
                let out = ad::bind_primitive_with_parent(
                    parent,
                    op,
                    &[Arc::clone(x), Arc::clone(y)],
                    &JaxprParams::default(),
                    provider,
                )?;
                if ad::is_zero(dx) && ad::is_zero(dy) {
                    let zero = ad::p2tz_core(&out, provider)?;
                    return Ok((out, zero));
                }
                let balanced_cmp = |a: &CoreIrValue, b: &CoreIrValue| -> Result<CoreIrValue, CoreIrError> {
                    let gt_mask = ad::bind_primitive_with_parent(
                        parent,
                        lax::gt_p(),
                        &[Arc::clone(a), Arc::clone(b)],
                        &JaxprParams::default(),
                        provider,
                    )?;
                    let eq_mask = ad::bind_primitive_with_parent(
                        parent,
                        lax::eq_p(),
                        &[Arc::clone(a), Arc::clone(b)],
                        &JaxprParams::default(),
                        provider,
                    )?;
                    let zero = scalar_like_value(parent, a, 0.0, provider)?;
                    let half = scalar_like_value(parent, a, 0.5, provider)?;
                    let one = scalar_like_value(parent, a, 1.0, provider)?;
                    let eq_branch = ad::bind_primitive_with_parent(
                        parent,
                        lax::select_p(),
                        &[eq_mask, zero, half],
                        &JaxprParams::default(),
                        provider,
                    )?;
                    ad::bind_primitive_with_parent(
                        parent,
                        lax::select_p(),
                        &[gt_mask, eq_branch, one],
                        &JaxprParams::default(),
                        provider,
                    )
                };
                let lhs_term = if ad::is_zero(dx) {
                    None
                } else {
                    let w = if is_max {
                        balanced_cmp(x, y)?
                    } else {
                        balanced_cmp(y, x)?
                    };
                    Some(ad::bind_primitive_with_parent(
                        parent,
                        lax::mul_p(),
                        &[Arc::clone(dx), w],
                        &JaxprParams::default(),
                        provider,
                    )?)
                };
                let rhs_term = if ad::is_zero(dy) {
                    None
                } else {
                    let w = if is_max {
                        balanced_cmp(y, x)?
                    } else {
                        balanced_cmp(x, y)?
                    };
                    Some(ad::bind_primitive_with_parent(
                        parent,
                        lax::mul_p(),
                        &[Arc::clone(dy), w],
                        &JaxprParams::default(),
                        provider,
                    )?)
                };
                let tangent = match (lhs_term, rhs_term) {
                    (Some(l), Some(r)) => ad::bind_primitive_with_parent(
                        parent,
                        lax::add_p(),
                        &[l, r],
                        &JaxprParams::default(),
                        provider,
                    )?,
                    (Some(l), None) => l,
                    (None, Some(r)) => r,
                    (None, None) => unreachable!(),
                };
                Ok((out, tangent))
            }),
        );
    }

    // select_n JVP + transpose (2-case bool selector)
    let select_prim = lax::select_p().as_primitive().expect("select_n");
    ad::register_jvp(
        &select_prim,
        Arc::new(|parent, primals, tangents, _params, provider| {
            let out = ad::bind_primitive_with_parent(
                parent,
                lax::select_p(),
                primals,
                &JaxprParams::default(),
                provider,
            )?;
            if primals.len() != 3 || (ad::is_zero(&tangents[1]) && ad::is_zero(&tangents[2])) {
                let zero = ad::p2tz_core(&out, provider)?;
                return Ok((out, zero));
            }
            let df = if ad::is_zero(&tangents[1]) {
                ad::instantiate_zeros(Arc::clone(&tangents[1]), provider)?
            } else {
                Arc::clone(&tangents[1])
            };
            let dt = if ad::is_zero(&tangents[2]) {
                ad::instantiate_zeros(Arc::clone(&tangents[2]), provider)?
            } else {
                Arc::clone(&tangents[2])
            };
            let tangent = ad::bind_primitive_with_parent(
                parent,
                lax::select_p(),
                &[Arc::clone(&primals[0]), df, dt],
                &JaxprParams::default(),
                provider,
            )?;
            Ok((out, tangent))
        }),
    );
    ad::register_transpose(
        &select_prim,
        Arc::new(|ct, primals, _params, provider| {
            if primals.len() != 3 || ad::is_undefined_primal(&primals[0]) {
                return Err(type_error("select_n transpose expects 2-case bool selector with concrete predicate"));
            }
            if ad::is_zero(&ct) {
                return Ok(vec![None; primals.len()]);
            }
            let zero = scalar_like_value(None, &ct, 0.0, provider)?;
            let ct_false = if ad::is_undefined_primal(&primals[1]) {
                Some(provider.eval_primitive(
                    lax::select_p(),
                    &[Arc::clone(&primals[0]), Arc::clone(&ct), Arc::clone(&zero)],
                    &JaxprParams::default(),
                )?)
            } else {
                None
            };
            let ct_true = if ad::is_undefined_primal(&primals[2]) {
                Some(provider.eval_primitive(
                    lax::select_p(),
                    &[Arc::clone(&primals[0]), zero, ct],
                    &JaxprParams::default(),
                )?)
            } else {
                None
            };
            Ok(vec![None, ct_false, ct_true])
        }),
    );

    // clamp(min, x, max) JVP
    ad::register_jvp(
        &lax::clamp_p().as_primitive().expect("clamp"),
        Arc::new(|parent, primals, tangents, _params, provider| {
            let (lo, x, hi) = (&primals[0], &primals[1], &primals[2]);
            let (dlo, dx, dhi) = (&tangents[0], &tangents[1], &tangents[2]);
            let out = ad::bind_primitive_with_parent(
                parent,
                lax::clamp_p(),
                primals,
                &JaxprParams::default(),
                provider,
            )?;
            if ad::is_zero(dlo) && ad::is_zero(dx) && ad::is_zero(dhi) {
                let zero = ad::p2tz_core(&out, provider)?;
                return Ok((out, zero));
            }
            let zero = scalar_like_value(parent, &out, 0.0, provider)?;
            let mut acc: Option<CoreIrValue> = None;
            let mut add_term = |term: CoreIrValue| -> Result<(), CoreIrError> {
                acc = Some(match acc.take() {
                    None => term,
                    Some(prev) => ad::bind_primitive_with_parent(
                        parent,
                        lax::add_p(),
                        &[prev, term],
                        &JaxprParams::default(),
                        provider,
                    )?,
                });
                Ok(())
            };
            // Upstream `jax/_src/lax/lax.py:8724-8732`: strict inequalities on operand,
            // and `gt(lo, x) & lt(lo, hi)` on min (so min >= max selects max).
            if !ad::is_zero(dx) {
                let gt_lo = ad::bind_primitive_with_parent(parent, lax::gt_p(), &[Arc::clone(x), Arc::clone(lo)], &JaxprParams::default(), provider)?;
                let lt_hi = ad::bind_primitive_with_parent(parent, lax::lt_p(), &[Arc::clone(x), Arc::clone(hi)], &JaxprParams::default(), provider)?;
                let in_range = ad::bind_primitive_with_parent(parent, lax::and_p(), &[gt_lo, lt_hi], &JaxprParams::default(), provider)?;
                let t = ad::bind_primitive_with_parent(parent, lax::select_p(), &[in_range, Arc::clone(&zero), Arc::clone(dx)], &JaxprParams::default(), provider)?;
                add_term(t)?;
            }
            if !ad::is_zero(dlo) {
                let gt_x = ad::bind_primitive_with_parent(parent, lax::gt_p(), &[Arc::clone(lo), Arc::clone(x)], &JaxprParams::default(), provider)?;
                let lt_hi = ad::bind_primitive_with_parent(parent, lax::lt_p(), &[Arc::clone(lo), Arc::clone(hi)], &JaxprParams::default(), provider)?;
                let use_lo = ad::bind_primitive_with_parent(parent, lax::and_p(), &[gt_x, lt_hi], &JaxprParams::default(), provider)?;
                let t = ad::bind_primitive_with_parent(parent, lax::select_p(), &[use_lo, Arc::clone(&zero), Arc::clone(dlo)], &JaxprParams::default(), provider)?;
                add_term(t)?;
            }
            if !ad::is_zero(dhi) {
                let gt_hi = ad::bind_primitive_with_parent(parent, lax::gt_p(), &[Arc::clone(x), Arc::clone(hi)], &JaxprParams::default(), provider)?;
                let t = ad::bind_primitive_with_parent(parent, lax::select_p(), &[gt_hi, zero, Arc::clone(dhi)], &JaxprParams::default(), provider)?;
                add_term(t)?;
            }
            Ok((out, acc.expect("at least one nonzero tangent")))
        }),
    );

    // Power: pow
    ad::register_jvp(
        &lax::pow_p().as_primitive().expect("pow"),
        Arc::new(|parent, primals, tangents, _params, provider| {
            let x = &primals[0];
            let y = &primals[1];
            let dx = &tangents[0];
            let dy = &tangents[1];
            let out = ad::bind_primitive_with_parent(
                parent,
                lax::pow_p(),
                &[Arc::clone(x), Arc::clone(y)],
                &JaxprParams::default(),
                provider,
            )?;
            let t_x = if ad::is_zero(dx) {
                None
            } else {
                // Upstream `jax/_src/lax/lax.py:5758-5762` (`_pow_jvp_lhs`):
                // select(y == 0, 0, replace_zero(y) * x^(y - 1)) so d(0^0)/dx = 0.
                let zero = scalar_like_value(parent, y, 0.0, provider)?;
                let one = scalar_like_value(parent, y, 1.0, provider)?;
                let is_zero_y = ad::bind_primitive_with_parent(
                    parent,
                    lax::eq_p(),
                    &[Arc::clone(y), Arc::clone(&zero)],
                    &JaxprParams::default(),
                    provider,
                )?;
                let y_safe = ad::bind_primitive_with_parent(
                    parent,
                    lax::select_p(),
                    &[Arc::clone(&is_zero_y), Arc::clone(y), Arc::clone(&one)],
                    &JaxprParams::default(),
                    provider,
                )?;
                let ym1 = ad::bind_primitive_with_parent(
                    parent,
                    lax::sub_p(),
                    &[Arc::clone(y), one],
                    &JaxprParams::default(),
                    provider,
                )?;
                let x_ym1 = ad::bind_primitive_with_parent(
                    parent,
                    lax::pow_p(),
                    &[Arc::clone(x), ym1],
                    &JaxprParams::default(),
                    provider,
                )?;
                let raw_coeff = ad::bind_primitive_with_parent(
                    parent,
                    lax::mul_p(),
                    &[y_safe, x_ym1],
                    &JaxprParams::default(),
                    provider,
                )?;
                let coeff = ad::bind_primitive_with_parent(
                    parent,
                    lax::select_p(),
                    &[is_zero_y, raw_coeff, zero],
                    &JaxprParams::default(),
                    provider,
                )?;
                Some(ad::bind_primitive_with_parent(
                    parent,
                    lax::mul_p(),
                    &[coeff, Arc::clone(dx)],
                    &JaxprParams::default(),
                    provider,
                )?)
            };
            let t_y = if ad::is_zero(dy) {
                None
            } else {
                // Upstream lax._pow_jvp_rhs: replace x == 0 with 1 before log so
                // d(0^y)/dy = 0 * log(1) = 0 instead of 0 * (-inf) = NaN.
                let zero = scalar_like_value(parent, x, 0.0, provider)?;
                let one = scalar_like_value(parent, x, 1.0, provider)?;
                let is_zero_x = ad::bind_primitive_with_parent(
                    parent,
                    lax::eq_p(),
                    &[Arc::clone(x), zero],
                    &JaxprParams::default(),
                    provider,
                )?;
                let x_safe = ad::bind_primitive_with_parent(
                    parent,
                    lax::select_p(),
                    &[is_zero_x, Arc::clone(x), one],
                    &JaxprParams::default(),
                    provider,
                )?;
                let log_x = ad::bind_primitive_with_parent(
                    parent,
                    lax::log_p(),
                    &[x_safe],
                    &JaxprParams::default(),
                    provider,
                )?;
                let coeff = ad::bind_primitive_with_parent(
                    parent,
                    lax::mul_p(),
                    &[Arc::clone(&out), log_x],
                    &JaxprParams::default(),
                    provider,
                )?;
                Some(ad::bind_primitive_with_parent(
                    parent,
                    lax::mul_p(),
                    &[coeff, Arc::clone(dy)],
                    &JaxprParams::default(),
                    provider,
                )?)
            };
            let tangent = match (t_x, t_y) {
                (None, None) => ad::p2tz_core(&out, provider)?,
                (Some(a), None) | (None, Some(a)) => a,
                (Some(a), Some(b)) => ad::bind_primitive_with_parent(
                    parent,
                    lax::add_p(),
                    &[a, b],
                    &JaxprParams::default(),
                    provider,
                )?,
            };
            Ok((out, tangent))
        }),
    );

    // `jax/_src/lax/lax.py:5470`: `ad.primitive_jvps[conj_p] = partial(ad.linear_jvp, conj_p)`.
    // Reverse mode keeps `_conj_transpose_rule` (conj for complex inputs, real for
    // real inputs), so only the JVP half is registered here.
    let conj_prim = lax::conj_p().as_primitive().expect("conj");
    let conj_for_rule = conj_prim.clone();
    ad::register_jvp(
        &conj_prim,
        Arc::new(move |parent, primals, tangents, params, provider| {
            ad::linear_jvp(
                &conj_for_rule,
                parent,
                primals,
                tangents,
                params,
                provider,
            )
        }),
    );

    // `jax/_src/lax/slicing.py:1509`, `lax.py:5416` and `lax.py:5421`:
    // slice/real/imag use the generic `linear_jvp` rule.
    for prim_ref in [
        crate::_src::lax::lax::slice_p(),
        crate::_src::lax::lax::real_p(),
        crate::_src::lax::lax::imag_p(),
    ] {
        let prim = prim_ref.as_primitive().expect("linear primitive");
        let prim_for_rule = prim.clone();
        ad::register_jvp(
            &prim,
            Arc::new(move |parent, primals, tangents, params, provider| {
                ad::linear_jvp(
                    &prim_for_rule,
                    parent,
                    primals,
                    tangents,
                    params,
                    provider,
                )
            }),
        );
    }

    // `jax/_src/lax/lax.py:6465`: `_convert_element_type_jvp_rule`.
    let convert_prim = lax::convert_element_type_p()
        .as_primitive()
        .expect("convert_element_type");
    let convert_for_rule = convert_prim.clone();
    ad::register_jvp(
        &convert_prim,
        Arc::new(move |parent, primals, tangents, params, provider| {
            let prim_ref = PrimitiveRef::from(convert_for_rule.clone());
            let primal_out =
                ad::bind_primitive_with_parent(parent, &prim_ref, primals, params, provider)?;
            if tangents.iter().all(ad::is_zero) {
                return Ok((primal_out.clone(), ad::p2tz_core(&primal_out, provider)?));
            }
            let new_dtype = params
                .read()
                .ok()
                .and_then(|params| params.get("new_dtype").cloned())
                .and_then(|value| {
                    (&*value as &dyn Any)
                        .downcast_ref::<DType>()
                        .copied()
                })
                .ok_or_else(|| type_error("convert_element_type requires new_dtype"))?;
            let tangent_dtype = match crate::_src::core::primal_dtype_to_tangent_dtype(
                &crate::_src::dtypes::DynDType::Builtin(new_dtype),
            ) {
                crate::_src::dtypes::DynDType::Builtin(dtype) => dtype,
                crate::_src::dtypes::DynDType::Extended(extended) => extended.rules.tangent_dtype,
            };
            if tangent_dtype == DType::Float0 {
                return Ok((primal_out.clone(), ad::p2tz_core(&primal_out, provider)?));
            }
            let tangents = tangents
                .iter()
                .cloned()
                .map(|t| ad::instantiate_zeros(t, provider))
                .collect::<Result<Vec<_>, _>>()?;
            let tangent_out =
                ad::bind_primitive_with_parent(parent, &prim_ref, &tangents, params, provider)?;
            Ok((primal_out, tangent_out))
        }),
    );
    // `jax/_src/lax/lax.py:6450-6456, 6542`: `_convert_element_type_transpose_rule`.
    ad::register_transpose(
        &convert_prim,
        Arc::new(|ct, primals, _params, provider| {
            let up = (&*primals[0] as &dyn Any)
                .downcast_ref::<UndefinedPrimal>()
                .ok_or_else(|| type_error("convert_element_type transpose expects UndefinedPrimal"))?;
            let old_dtype = aval_to_shaped(&up.aval)?.dtype();
            if ad::is_zero(&ct) {
                return Ok(vec![None]);
            }
            let back_params = make_params(vec![(
                "new_dtype",
                Arc::new(old_dtype) as CoreIrValue,
            )]);
            let out = provider.eval_primitive(lax::convert_element_type_p(), &[ct], &back_params)?;
            Ok(vec![Some(out)])
        }),
    );

    // Shape & reduction linear primitives: reduce_sum, broadcast_in_dim, reshape, transpose, squeeze
    ad::deflinear2(
        &lax::reduce_sum_p().as_primitive().expect("reduce_sum"),
        Arc::new(|ct, primals, params, provider| {
            let up = (&*primals[0] as &dyn Any)
                .downcast_ref::<UndefinedPrimal>()
                .ok_or_else(|| type_error("reduce_sum transpose expects UndefinedPrimal"))?;
            let in_shape = shaped_usize_dims(&aval_to_shaped(&up.aval)?)?;
            let axes = read_usize_tuple_param(params, "axes")?;
            let kept: Vec<usize> = (0..in_shape.len())
                .filter(|d| !axes.contains(d))
                .collect();
            let b_params = make_params(vec![
                ("shape", usizes_param(&in_shape)),
                ("broadcast_dimensions", usizes_param(&kept)),
            ]);
            let out = provider.eval_primitive(lax::broadcast_in_dim_p(), &[ct], &b_params)?;
            Ok(vec![Some(out)])
        }),
    );

    ad::deflinear2(
        &lax::broadcast_in_dim_p()
            .as_primitive()
            .expect("broadcast_in_dim"),
        Arc::new(|ct, primals, params, provider| {
            let up = (&*primals[0] as &dyn Any)
                .downcast_ref::<UndefinedPrimal>()
                .ok_or_else(|| type_error("broadcast_in_dim transpose expects UndefinedPrimal"))?;
            let in_shape = shaped_usize_dims(&aval_to_shaped(&up.aval)?)?;
            let out_shape = read_usize_tuple_param(params, "shape")?;
            let bdims = read_usize_tuple_param(params, "broadcast_dimensions")?;
            let mut sum_axes = Vec::new();
            for (d, &size) in out_shape.iter().enumerate() {
                if let Some(pos) = bdims.iter().position(|&b| b == d) {
                    if in_shape[pos] == 1 && size > 1 {
                        sum_axes.push(d);
                    }
                } else {
                    sum_axes.push(d);
                }
            }
            let mut res = ct;
            if !sum_axes.is_empty() {
                let r_params = make_params(vec![("axes", usizes_param(&sum_axes))]);
                res = provider.eval_primitive(lax::reduce_sum_p(), &[res], &r_params)?;
            }
            let cur_shape = shaped_usize_dims(&aval_to_shaped(&ad::typeof_core(provider, &res)?)?)?;
            if cur_shape != in_shape {
                let rs_params = make_params(vec![("new_sizes", usizes_param(&in_shape))]);
                res = provider.eval_primitive(lax::reshape_p(), &[res], &rs_params)?;
            }
            Ok(vec![Some(res)])
        }),
    );

    ad::deflinear2(
        &lax::reshape_p().as_primitive().expect("reshape"),
        Arc::new(|ct, primals, _params, provider| {
            let up = (&*primals[0] as &dyn Any)
                .downcast_ref::<UndefinedPrimal>()
                .ok_or_else(|| type_error("reshape transpose expects UndefinedPrimal"))?;
            let in_shape = shaped_usize_dims(&aval_to_shaped(&up.aval)?)?;
            let rs_params = make_params(vec![("new_sizes", usizes_param(&in_shape))]);
            let out = provider.eval_primitive(lax::reshape_p(), &[ct], &rs_params)?;
            Ok(vec![Some(out)])
        }),
    );

    ad::deflinear2(
        &lax::transpose_p().as_primitive().expect("transpose"),
        Arc::new(|ct, _primals, params, provider| {
            let perm = read_usize_tuple_param(params, "permutation")?;
            let mut inv = vec![0usize; perm.len()];
            for (i, &p) in perm.iter().enumerate() {
                inv[p] = i;
            }
            let t_params = make_params(vec![("permutation", usizes_param(&inv))]);
            let out = provider.eval_primitive(lax::transpose_p(), &[ct], &t_params)?;
            Ok(vec![Some(out)])
        }),
    );

    ad::deflinear2(
        &lax::squeeze_p().as_primitive().expect("squeeze"),
        Arc::new(|ct, primals, _params, provider| {
            let up = (&*primals[0] as &dyn Any)
                .downcast_ref::<UndefinedPrimal>()
                .ok_or_else(|| type_error("squeeze transpose expects UndefinedPrimal"))?;
            let in_shape = shaped_usize_dims(&aval_to_shaped(&up.aval)?)?;
            let rs_params = make_params(vec![("new_sizes", usizes_param(&in_shape))]);
            let out = provider.eval_primitive(lax::reshape_p(), &[ct], &rs_params)?;
            Ok(vec![Some(out)])
        }),
    );

    // Bilinear: dot_general
    ad::defbilinear(
        &lax::dot_general_p().as_primitive().expect("dot_general"),
        Arc::new(|ct, x_up, y, params, provider| {
            let ((lc, rc), (lb, rb)) =
                lax::param_dimension_numbers(params).map_err(CoreIrError::Source)?;
            let x_shape = shaped_usize_dims(&aval_to_shaped(&undefined_or_val_aval(x_up, provider)?)?)?;
            let y_shape = shaped_usize_dims(&aval_to_shaped(&ad::typeof_core(provider, y)?)?)?;
            dot_general_transpose_side(ct, y, &x_shape, &y_shape, &lc, &rc, &lb, &rb, true, provider)
        }),
        Arc::new(|ct, x, y_up, params, provider| {
            let ((lc, rc), (lb, rb)) =
                lax::param_dimension_numbers(params).map_err(CoreIrError::Source)?;
            let x_shape = shaped_usize_dims(&aval_to_shaped(&ad::typeof_core(provider, x)?)?)?;
            let y_shape = shaped_usize_dims(&aval_to_shaped(&undefined_or_val_aval(y_up, provider)?)?)?;
            dot_general_transpose_side(ct, x, &y_shape, &x_shape, &rc, &lc, &rb, &lb, false, provider)
        }),
    );

    // Linearize + reverse-mode transpose for `remat_p`
    let remat_prim = ad_checkpoint::remat_p().as_primitive().expect("remat");
    ad::register_linearize(
        &remat_prim,
        Arc::new(|parent, is_vjp, in_nzs, primals, params, provider| {
            let sub = params
                .read()
                .expect("remat params lock")
                .get("jaxpr")
                .and_then(|v| v.downcast_ref::<Jaxpr>().cloned())
                .ok_or_else(|| type_error("remat linearize requires a jaxpr parameter"))?;
            let out_count = sub.out_avals().len();
            let instantiate = vec![false; out_count];
            let lin = ad::linearize_jaxpr(&sub, in_nzs, &instantiate, &[false], is_vjp, provider)
                .map_err(jaxpr_err_to_core)?;
            let (fwd_no_consts, fwd_consts) =
                partial_eval::separate_consts(&lin.fwd_jaxpr).map_err(jaxpr_err_to_core)?;
            let mut fwd_args = fwd_consts;
            fwd_args.extend(primals.iter().cloned());
            let fwd_packed = ad_checkpoint::remat_bind(
                &fwd_args,
                fwd_no_consts,
                true,
                true,
                Some(ad_checkpoint::param_remat_policy(params)),
                parent,
                provider,
            )?;
            let fwd_outs = ad::unpack_multi_values(&fwd_packed)?;
            let (out_primals_slice, residuals_slice) = fwd_outs.split_at(out_count);
            let out_primals = out_primals_slice.to_vec();
            let residuals = residuals_slice.to_vec();
            let tangent_jaxpr = lin.tangent_jaxpr;
            let policy = ad_checkpoint::param_remat_policy(params);
            let linearized: ad::LinearizedFn = Box::new(
                move |tangent_parent, res, _sres, tangents, lin_provider| {
                    let mut args = Vec::with_capacity(res.len() + tangents.len());
                    args.extend(res.iter().cloned());
                    args.extend(tangents.iter().cloned());
                    ad_checkpoint::remat_bind(
                        &args,
                        tangent_jaxpr.clone(),
                        true,
                        true,
                        Some(policy.clone()),
                        tangent_parent,
                        lin_provider,
                    )
                },
            );
            Ok(ad::LinearizeRuleOutput {
                primal_out: Arc::new(JaxprTuple::new(out_primals)) as CoreIrValue,
                tangent_nzs_out: lin.out_nonzeros,
                residuals,
                structured_res: None,
                linearized,
            })
        }),
    );
    ad::register_transpose(
        &remat_prim,
        Arc::new(|ct, primals, params, provider| {
            let sub = params
                .read()
                .expect("remat params lock")
                .get("jaxpr")
                .and_then(|v| v.downcast_ref::<Jaxpr>().cloned())
                .ok_or_else(|| type_error("remat transpose requires a jaxpr parameter"))?;
            upgrade_jaxpr_vars_for_ct(&sub);
            let sub_consts = sub.consts().read().expect("sub jaxpr consts lock").clone();
            let cts_in = ad::unpack_multi_values(&ct)?;
            let (cts_out, _) = run_backward_pass(&sub, &sub_consts, primals, &cts_in, provider)?;
            Ok(cts_out.into_iter().map(Some).collect())
        }),
    );

    // `jax/_src/lax/lax.py:10577-10585`: `_reduce_chooser_jvp_rule` for reduce_max/reduce_min.
    for prim_ref in [lax::reduce_max_p(), lax::reduce_min_p()] {
        ad::defjvp2(
            &prim_ref.as_primitive().expect("reduce_max/min"),
            vec![Some(Arc::new(|parent, g, ans, primals, params, provider| {
                let operand = &primals[0];
                let axes = read_usize_tuple_param(params, "axes")?;
                let in_shape = shaped_usize_dims(&aval_to_shaped(&ad::typeof_core(provider, operand)?)?)?;
                let mut reshaped_shape = in_shape.clone();
                for &ax in &axes {
                    if ax < reshaped_shape.len() {
                        reshaped_shape[ax] = 1;
                    }
                }
                let rs_params = make_params(vec![("new_sizes", usizes_param(&reshaped_shape))]);
                let ans_rs = ad::bind_primitive_with_parent(
                    parent,
                    lax::reshape_p(),
                    &[Arc::clone(ans)],
                    &rs_params,
                    provider,
                )?;
                let all_dims: Vec<usize> = (0..in_shape.len()).collect();
                let b_params = make_params(vec![
                    ("shape", usizes_param(&in_shape)),
                    ("broadcast_dimensions", usizes_param(&all_dims)),
                ]);
                let ans_b = ad::bind_primitive_with_parent(
                    parent,
                    lax::broadcast_in_dim_p(),
                    &[ans_rs],
                    &b_params,
                    provider,
                )?;
                let eq_mask = ad::bind_primitive_with_parent(
                    parent,
                    lax::eq_p(),
                    &[Arc::clone(operand), ans_b],
                    &JaxprParams::default(),
                    provider,
                )?;
                let g_dtype = aval_to_shaped(&ad::typeof_core(provider, &g)?)?.dtype();
                let cast_params = make_params(vec![("new_dtype", Arc::new(g_dtype) as CoreIrValue)]);
                let indicators = ad::bind_primitive_with_parent(
                    parent,
                    lax::convert_element_type_p(),
                    &[eq_mask],
                    &cast_params,
                    provider,
                )?;
                let red_params = make_params(vec![("axes", usizes_param(&axes))]);
                let counts = ad::bind_primitive_with_parent(
                    parent,
                    lax::reduce_sum_p(),
                    &[Arc::clone(&indicators)],
                    &red_params,
                    provider,
                )?;
                let weighted = ad::bind_primitive_with_parent(
                    parent,
                    lax::mul_p(),
                    &[g, indicators],
                    &JaxprParams::default(),
                    provider,
                )?;
                let numerator = ad::bind_primitive_with_parent(
                    parent,
                    lax::reduce_sum_p(),
                    &[weighted],
                    &red_params,
                    provider,
                )?;
                ad::bind_primitive_with_parent(
                    parent,
                    lax::div_p(),
                    &[numerator, counts],
                    &JaxprParams::default(),
                    provider,
                )
            }))],
        );
    }

    // `jax/_src/lax/control_flow/conditionals.py:596-620`: `_cond_jvp`.
    let cond_prim = lax::cond_p().as_primitive().expect("cond");
    ad::register_jvp(
        &cond_prim,
        Arc::new(|parent, primals, tangents, params, provider| {
            let branches = lax::read_branches(params).map_err(CoreIrError::Source)?;
            let ops_nz: Vec<bool> = tangents[1..].iter().map(|t| !ad::is_zero(t)).collect();
            let out_len = branches
                .first()
                .map(|b| b.out_avals().len())
                .unwrap_or(0);
            let mut out_nz = vec![false; out_len];
            for b in &branches {
                let (_, b_nz) =
                    ad::jvp_jaxpr(b, &ops_nz, &vec![false; b.out_avals().len()], provider)
                        .map_err(jaxpr_err_to_core)?;
                for (acc, nz) in out_nz.iter_mut().zip(b_nz) {
                    *acc |= nz;
                }
            }
            let branches_jvp: Vec<CoreIrValue> = branches
                .iter()
                .map(|b| {
                    let (jb, _) = ad::jvp_jaxpr(b, &ops_nz, &out_nz, provider)
                        .map_err(jaxpr_err_to_core)?;
                    Ok(Arc::new(jb) as CoreIrValue)
                })
                .collect::<Result<_, CoreIrError>>()?;
            let mut new_params_map = params.read().expect("cond params lock").clone();
            new_params_map.insert(
                "branches".to_owned(),
                Arc::new(crate::_src::tree_util::RustTreeTuple(branches_jvp)) as CoreIrValue,
            );
            let new_params: JaxprParams = Arc::new(RwLock::new(new_params_map));
            let mut args = primals.to_vec();
            for t in &tangents[1..] {
                if !ad::is_zero(t) {
                    args.push(Arc::clone(t));
                }
            }
            let packed = ad::bind_primitive_with_parent(
                parent,
                lax::cond_p(),
                &args,
                &new_params,
                provider,
            )?;
            let outs = ad::unpack_multi_values(&packed)?;
            let (out_primals, out_t_nz) = outs.split_at(out_len);
            let mut t_iter = out_t_nz.iter();
            let mut out_tangents = Vec::with_capacity(out_len);
            for (p, &nz) in out_primals.iter().zip(out_nz.iter()) {
                if nz {
                    out_tangents.push(Arc::clone(
                        t_iter
                            .next()
                            .ok_or_else(|| value_error("cond jvp tangent count mismatch"))?,
                    ));
                } else {
                    out_tangents.push(ad::p2tz_core(p, provider)?);
                }
            }
            Ok((
                Arc::new(JaxprTuple::new(out_primals.to_vec())) as CoreIrValue,
                Arc::new(JaxprTuple::new(out_tangents)) as CoreIrValue,
            ))
        }),
    );

    // `jax/_src/lax/control_flow/conditionals.py:539-595`: `_cond_linearize`.
    ad::register_linearize(
        &cond_prim,
        Arc::new(|parent, is_vjp, in_nzs, primals, params, provider| {
            let branches = lax::read_branches(params).map_err(CoreIrError::Source)?;
            if in_nzs.first().copied().unwrap_or(false) {
                return Err(type_error("cond index cannot be differentiated"));
            }
            let ops_nz = &in_nzs[1..];
            let out_len = branches
                .first()
                .map(|b| b.out_avals().len())
                .unwrap_or(0);
            let mut out_nz = vec![false; out_len];
            for b in &branches {
                let res = ad::linearize_jaxpr(
                    b,
                    ops_nz,
                    &vec![false; b.out_avals().len()],
                    &[false],
                    is_vjp,
                    provider,
                )
                .map_err(jaxpr_err_to_core)?;
                for (acc, nz) in out_nz.iter_mut().zip(res.out_nonzeros) {
                    *acc |= nz;
                }
            }
            let lin_results: Vec<ad::LinearizeJaxprResult> = branches
                .iter()
                .map(|b| {
                    ad::linearize_jaxpr(b, ops_nz, &out_nz, &[false], is_vjp, provider)
                        .map_err(jaxpr_err_to_core)
                })
                .collect::<Result<_, CoreIrError>>()?;

            // Merge per-branch residual avals so all fwd/tangent branches share identical signatures.
            let mut merged_res_avals: Vec<AbstractValueRef> = Vec::new();
            let mut branch_res_slots: Vec<Vec<usize>> = Vec::with_capacity(lin_results.len());
            for lin in &lin_results {
                let res_avals = &lin.fwd_out_avals[out_len..];
                let mut used = vec![false; merged_res_avals.len()];
                let mut slots = Vec::with_capacity(res_avals.len());
                for aval in res_avals {
                    if let Some(slot) = (0..merged_res_avals.len()).find(|&idx| {
                        !used[idx]
                            && match (
                                aval_to_shaped(&merged_res_avals[idx]),
                                aval_to_shaped(aval),
                            ) {
                                (Ok(a), Ok(b)) => a.shape() == b.shape() && a.dtype() == b.dtype(),
                                _ => merged_res_avals[idx].ptr_eq(aval),
                            }
                    }) {
                        used[slot] = true;
                        slots.push(slot);
                    } else {
                        let slot = merged_res_avals.len();
                        merged_res_avals.push(aval.clone());
                        used.push(true);
                        slots.push(slot);
                    }
                }
                branch_res_slots.push(slots);
            }

            let src = provider.current_source_info();
            let mut joined_fwd_branches: Vec<CoreIrValue> =
                Vec::with_capacity(lin_results.len());
            let mut joined_tangent_branches: Vec<CoreIrValue> =
                Vec::with_capacity(lin_results.len());
            for (lin, slots) in lin_results.iter().zip(branch_res_slots.iter()) {
                let fwd_dbg = lin.fwd_jaxpr.debug_info().with_unknown_names();
                let fwd_trace = DynamicJaxprTrace::new(Some(fwd_dbg.clone()), None, false, false);
                let in_tracers: Vec<CoreIrValue> = lin
                    .fwd_jaxpr
                    .in_avals()
                    .iter()
                    .map(|a| {
                        Arc::new(partial_eval::dynamic_new_arg(
                            &fwd_trace,
                            a.clone(),
                            src.clone(),
                        )) as CoreIrValue
                    })
                    .collect();
                let fwd_consts = lin.fwd_jaxpr.consts().read().expect("fwd consts lock").clone();
                let fwd_outs = {
                    let _g = push_active_dynamic_trace(Some(fwd_trace.clone()));
                    let mut bridge = ApiJaxprEvalBridge;
                    core::eval_jaxpr(&lin.fwd_jaxpr, &fwd_consts, &in_tracers, false, &mut bridge)
                        .map_err(jaxpr_err_to_core)?
                };
                let mut joined_outs: Vec<CoreIrValue> = fwd_outs[..out_len].to_vec();
                let branch_res = &fwd_outs[out_len..];
                for (slot, aval) in merged_res_avals.iter().enumerate() {
                    if let Some(pos) = slots.iter().position(|&s| s == slot) {
                        joined_outs.push(Arc::clone(&branch_res[pos]));
                    } else {
                        let sh = aval_to_shaped(aval)?;
                        let dims = shaped_usize_dims(&sh)?;
                        let _active =
                            partial_eval::push_active_dynamic_trace(Some(fwd_trace.clone()));
                        joined_outs.push(lax::empty(&dims, sh.dtype())?);
                    }
                }
                let out_tracers: Vec<partial_eval::DynamicJaxprTracer> = joined_outs
                    .iter()
                    .map(|v| {
                        partial_eval::dynamic_to_jaxpr_tracer(
                            &fwd_trace,
                            partial_eval::DynamicJaxprValue::Known(Arc::clone(v)),
                            src.clone(),
                            provider,
                        )
                    })
                    .collect::<Result<_, _>>()?;
                let (j_fwd_raw, j_fwd_consts) = fwd_trace
                    .owner()
                    .to_jaxpr(&out_tracers, fwd_dbg, provider)
                    .map_err(jaxpr_err_to_core)?;
                fwd_trace.owner().invalidate();
                let j_fwd = j_fwd_raw.with_consts(j_fwd_consts).map_err(jaxpr_err_to_core)?;
                joined_fwd_branches.push(Arc::new(j_fwd) as CoreIrValue);

                // Joined tangent jaxpr takes [merged_res_avals..., nz_tangent_avals...].
                let tan_dbg = lin.tangent_jaxpr.debug_info().with_unknown_names();
                let tan_trace = DynamicJaxprTrace::new(Some(tan_dbg.clone()), None, false, false);
                let res_tracers: Vec<CoreIrValue> = merged_res_avals
                    .iter()
                    .map(|a| {
                        Arc::new(partial_eval::dynamic_new_arg(
                            &tan_trace,
                            a.clone(),
                            src.clone(),
                        )) as CoreIrValue
                    })
                    .collect();
                let nz_tan_start = slots.len();
                let tan_in_avals = lin.tangent_jaxpr.in_avals();
                let nz_tan_tracers: Vec<CoreIrValue> = tan_in_avals[nz_tan_start..]
                    .iter()
                    .map(|a| {
                        Arc::new(partial_eval::dynamic_new_arg(
                            &tan_trace,
                            a.clone(),
                            src.clone(),
                        )) as CoreIrValue
                    })
                    .collect();
                let mut eval_args: Vec<CoreIrValue> =
                    slots.iter().map(|&s| Arc::clone(&res_tracers[s])).collect();
                eval_args.extend(nz_tan_tracers);
                let tan_consts = lin
                    .tangent_jaxpr
                    .consts()
                    .read()
                    .expect("tan consts lock")
                    .clone();
                let tan_outs = {
                    let _g = push_active_dynamic_trace(Some(tan_trace.clone()));
                    let mut bridge = ApiJaxprEvalBridge;
                    core::eval_jaxpr(
                        &lin.tangent_jaxpr,
                        &tan_consts,
                        &eval_args,
                        false,
                        &mut bridge,
                    )
                    .map_err(jaxpr_err_to_core)?
                };
                let tan_out_tracers: Vec<partial_eval::DynamicJaxprTracer> = tan_outs
                    .iter()
                    .map(|v| {
                        partial_eval::dynamic_to_jaxpr_tracer(
                            &tan_trace,
                            partial_eval::DynamicJaxprValue::Known(Arc::clone(v)),
                            src.clone(),
                            provider,
                        )
                    })
                    .collect::<Result<_, _>>()?;
                let (j_tan_raw, j_tan_consts) = tan_trace
                    .owner()
                    .to_jaxpr(&tan_out_tracers, tan_dbg, provider)
                    .map_err(jaxpr_err_to_core)?;
                tan_trace.owner().invalidate();
                let j_tan = j_tan_raw.with_consts(j_tan_consts).map_err(jaxpr_err_to_core)?;
                joined_tangent_branches.push(Arc::new(j_tan) as CoreIrValue);
            }

            let mut fwd_params_map = params.read().expect("cond params lock").clone();
            fwd_params_map.insert(
                "branches".to_owned(),
                Arc::new(crate::_src::tree_util::RustTreeTuple(joined_fwd_branches)) as CoreIrValue,
            );
            let fwd_params: JaxprParams = Arc::new(RwLock::new(fwd_params_map));
            let packed = ad::bind_primitive_with_parent(
                parent,
                lax::cond_p(),
                primals,
                &fwd_params,
                provider,
            )?;
            let outs = ad::unpack_multi_values(&packed)?;
            let out_primals = outs[..out_len].to_vec();
            let mut residuals = Vec::with_capacity(1 + outs.len() - out_len);
            residuals.push(Arc::clone(&primals[0]));
            residuals.extend_from_slice(&outs[out_len..]);

            let mut tan_params_map = params.read().expect("cond params lock").clone();
            tan_params_map.insert(
                "branches".to_owned(),
                Arc::new(crate::_src::tree_util::RustTreeTuple(joined_tangent_branches))
                    as CoreIrValue,
            );
            let tan_params: JaxprParams = Arc::new(RwLock::new(tan_params_map));
            let out_nz_clone = out_nz.clone();
            let out_t_avals: Vec<AbstractValueRef> = out_primals
                .iter()
                .map(|p| Ok(ad::typeof_core(provider, p)?.to_tangent_aval()?))
                .collect::<Result<_, CoreIrError>>()?;
            let linearized: ad::LinearizedFn = Box::new(
                move |tan_parent, res, _sres, tangents, lin_provider| {
                    let mut args = res.to_vec();
                    for t in tangents {
                        if !ad::is_zero(t) {
                            args.push(Arc::clone(t));
                        }
                    }
                    let packed = ad::bind_primitive_with_parent(
                        tan_parent,
                        lax::cond_p(),
                        &args,
                        &tan_params,
                        lin_provider,
                    )?;
                    let nz_outs = ad::unpack_multi_values(&packed)?;
                    let mut it = nz_outs.into_iter();
                    let mut full_outs = Vec::with_capacity(out_nz_clone.len());
                    for (&nz, aval) in out_nz_clone.iter().zip(out_t_avals.iter()) {
                        if nz {
                            full_outs.push(
                                it.next()
                                    .ok_or_else(|| value_error("cond tangent output mismatch"))?,
                            );
                        } else {
                            full_outs.push(Arc::new(Zero::new(aval.clone())) as CoreIrValue);
                        }
                    }
                    Ok(Arc::new(JaxprTuple::new(full_outs)) as CoreIrValue)
                },
            );
            Ok(ad::LinearizeRuleOutput {
                primal_out: Arc::new(JaxprTuple::new(out_primals)) as CoreIrValue,
                tangent_nzs_out: out_nz,
                residuals,
                structured_res: None,
                linearized,
            })
        }),
    );

    // `jax/_src/lax/control_flow/conditionals.py:934-975`: `_cond_transpose_fancy` (value grads).
    ad::register_transpose(
        &cond_prim,
        Arc::new(|ct, primals, params, provider| {
            let branches = lax::read_branches(params).map_err(CoreIrError::Source)?;
            if ad::is_undefined_primal(&primals[0]) {
                return Err(type_error("cond index cannot be transposed"));
            }
            let cts_in = ad::unpack_multi_values(&ct)?;
            let arg_primals = &primals[1..];
            let src = provider.current_source_info();
            let trace_branch = |b: &Jaxpr,
                                keep_mask: Option<&[bool]>|
             -> Result<(Jaxpr, Vec<bool>), CoreIrError> {
                upgrade_jaxpr_vars_for_ct(b);
                let dbg = b.debug_info().with_unknown_names();
                let trace = DynamicJaxprTrace::new(Some(dbg.clone()), None, false, false);
                let mut b_primals = Vec::with_capacity(arg_primals.len());
                for p in arg_primals {
                    if ad::is_undefined_primal(p) {
                        b_primals.push(Arc::clone(p));
                    } else {
                        let aval = ad::typeof_core(provider, p)?;
                        b_primals.push(Arc::new(partial_eval::dynamic_new_arg(
                            &trace,
                            aval,
                            src.clone(),
                        )) as CoreIrValue);
                    }
                }
                let mut b_cts = Vec::with_capacity(cts_in.len());
                for c in &cts_in {
                    if ad::is_zero(c) {
                        b_cts.push(Arc::clone(c));
                    } else {
                        let aval = ad::typeof_core(provider, c)?;
                        b_cts.push(Arc::new(partial_eval::dynamic_new_arg(
                            &trace,
                            aval,
                            src.clone(),
                        )) as CoreIrValue);
                    }
                }
                let b_consts = b.consts().read().expect("cond branch consts lock").clone();
                let (cts_out, _) = {
                    let _g = push_active_dynamic_trace(Some(trace.clone()));
                    run_backward_pass(b, &b_consts, &b_primals, &b_cts, provider)?
                };
                let nzs: Vec<bool> = cts_out.iter().map(|c| !ad::is_zero(c)).collect();
                let mut out_tracers = Vec::new();
                if let Some(mask) = keep_mask {
                    for (c, &keep) in cts_out.iter().zip(mask.iter()) {
                        if keep {
                            let val = ad::instantiate_zeros(Arc::clone(c), provider)?;
                            out_tracers.push(partial_eval::dynamic_to_jaxpr_tracer(
                                &trace,
                                partial_eval::DynamicJaxprValue::Known(val),
                                src.clone(),
                                provider,
                            )?);
                        }
                    }
                }
                let (t_raw, t_consts) = trace
                    .owner()
                    .to_jaxpr(&out_tracers, dbg, provider)
                    .map_err(jaxpr_err_to_core)?;
                trace.owner().invalidate();
                Ok((t_raw.with_consts(t_consts).map_err(jaxpr_err_to_core)?, nzs))
            };

            let mut out_nz = vec![false; arg_primals.len()];
            for b in &branches {
                let (_, b_nz) = trace_branch(b, None)?;
                for (acc, nz) in out_nz.iter_mut().zip(b_nz) {
                    *acc |= nz;
                }
            }
            for (acc, p) in out_nz.iter_mut().zip(arg_primals.iter()) {
                if !ad::is_undefined_primal(p) {
                    *acc = false;
                }
            }
            let trans_branches: Vec<CoreIrValue> = branches
                .iter()
                .map(|b| Ok(Arc::new(trace_branch(b, Some(&out_nz))?.0) as CoreIrValue))
                .collect::<Result<_, CoreIrError>>()?;
            let mut new_params_map = params.read().expect("cond params lock").clone();
            new_params_map.insert(
                "branches".to_owned(),
                Arc::new(crate::_src::tree_util::RustTreeTuple(trans_branches)) as CoreIrValue,
            );
            let new_params: JaxprParams = Arc::new(RwLock::new(new_params_map));
            let mut args = vec![Arc::clone(&primals[0])];
            for p in arg_primals {
                if !ad::is_undefined_primal(p) {
                    args.push(Arc::clone(p));
                }
            }
            for c in &cts_in {
                if !ad::is_zero(c) {
                    args.push(Arc::clone(c));
                }
            }
            let packed =
                provider.eval_primitive(lax::cond_p(), &args, &new_params)?;
            let mut nz_outs = ad::unpack_multi_values(&packed)?.into_iter();
            let mut result = vec![None];
            for &nz in &out_nz {
                result.push(if nz { nz_outs.next() } else { None });
            }
            Ok(result)
        }),
    );

    let _ = empty_params;
}

#[allow(clippy::too_many_arguments)]
fn dot_general_transpose_side(
    ct: CoreIrValue,
    other: &CoreIrValue,
    target_shape: &[usize],
    other_shape: &[usize],
    target_c: &[usize],
    other_c: &[usize],
    target_b: &[usize],
    other_b: &[usize],
    is_lhs: bool,
    provider: &dyn AdProvider,
) -> Result<CoreIrValue, CoreIrError> {
    let target_free: Vec<usize> = (0..target_shape.len())
        .filter(|d| !target_b.contains(d) && !target_c.contains(d))
        .collect();
    let other_free: Vec<usize> = (0..other_shape.len())
        .filter(|d| !other_b.contains(d) && !other_c.contains(d))
        .collect();
    let b_len = target_b.len();
    let ct_other_free: Vec<usize> = if is_lhs {
        let start = b_len + target_free.len();
        (start..start + other_free.len()).collect()
    } else {
        (b_len..b_len + other_free.len()).collect()
    };
    let ct_batch: Vec<usize> = (0..b_len).collect();
    let other_conj = maybe_conj(Arc::clone(other), provider)?;
    let raw = if ct_other_free.is_empty() && other_free.is_empty() && ct_batch.is_empty() && target_free.is_empty() {
        // Scalar cotangent times `other` (e.g. transpose of 1-D inner product).
        let ct_bcast = if other_shape.is_empty() {
            ct
        } else {
            let b_params = make_params(vec![
                ("shape", usizes_param(other_shape)),
                ("broadcast_dimensions", usizes_param(&[])),
            ]);
            provider.eval_primitive(lax::broadcast_in_dim_p(), &[ct], &b_params)?
        };
        provider.eval_primitive(
            lax::mul_p(),
            &[ct_bcast, other_conj],
            &JaxprParams::default(),
        )?
    } else {
        let new_dims: DotDimensionNumbers =
            ((ct_other_free, other_free), (ct_batch, other_b.to_vec()));
        let dot_params = make_params(vec![("dimension_numbers", dot_dims_param(&new_dims))]);
        provider.eval_primitive(
            lax::dot_general_p(),
            &[ct, other_conj],
            &dot_params,
        )?
    };

    // Output axes of `raw` are ordered: [target_b..., target_free..., target_c...].
    let mut produced_axes = Vec::with_capacity(target_shape.len());
    produced_axes.extend_from_slice(target_b);
    produced_axes.extend_from_slice(&target_free);
    produced_axes.extend_from_slice(target_c);
    let is_identity = produced_axes.iter().enumerate().all(|(i, &ax)| i == ax);
    if is_identity {
        return Ok(raw);
    }
    let mut perm = vec![0usize; produced_axes.len()];
    for (pos, &orig_axis) in produced_axes.iter().enumerate() {
        perm[orig_axis] = pos;
    }
    let t_params = make_params(vec![("permutation", usizes_param(&perm))]);
    provider.eval_primitive(lax::transpose_p(), &[raw], &t_params)
}

pub(super) fn broadcast_unbatched_shapes(a: &[usize], b: &[usize]) -> Result<Vec<usize>, CoreIrError> {
    let rank = a.len().max(b.len());
    let mut out = Vec::with_capacity(rank);
    for i in 0..rank {
        let da = if i + a.len() >= rank {
            a[i + a.len() - rank]
        } else {
            1
        };
        let db = if i + b.len() >= rank {
            b[i + b.len() - rank]
        } else {
            1
        };
        if da != db && da != 1 && db != 1 {
            return Err(value_error(format!(
                "incompatible shapes for broadcasting: {a:?} and {b:?}"
            )));
        }
        out.push(da.max(db));
    }
    Ok(out)
}

pub(super) fn align_batched_operand(
    parent: Option<&CoreIrValue>,
    val: CoreIrValue,
    mapped: bool,
    cur_shape: &[usize],
    target_shape: &[usize],
    provider: &dyn BatchProvider,
) -> Result<CoreIrValue, CoreIrError> {
    if cur_shape == target_shape {
        return Ok(val);
    }
    let unbatched_rank = if mapped {
        cur_shape.len() - 1
    } else {
        cur_shape.len()
    };
    let target_rank = target_shape.len();
    let mut bdims = Vec::with_capacity(cur_shape.len());
    if mapped {
        bdims.push(0);
    }
    let offset = target_rank - unbatched_rank;
    for i in 0..unbatched_rank {
        bdims.push(offset + i);
    }
    let b_params = make_params(vec![
        ("shape", usizes_param(target_shape)),
        ("broadcast_dimensions", usizes_param(&bdims)),
    ]);
    batching::bind_batch_primitive_with_parent(
        parent,
        lax::broadcast_in_dim_p(),
        &[val],
        &b_params,
        provider,
    )
}

/// Register a fancy batcher for binary elementwise primitives that emits
/// explicit `lax::broadcast_in_dim_p` so both operands always share identical
/// shapes in the resulting Jaxpr and StableHLO MLIR (never relying on implicit
/// size-1 or 0-D scalar broadcasting).
pub(super) fn register_explicit_broadcast_batcher(
    prim: &core::Primitive,
    _allow_implicit_host_broadcast: bool,
) {
    let prim_ref = PrimitiveRef::from(prim);
    batching::register_fancy_batcher(
        prim,
        Arc::new(move |parent, axis_data, args, dims, params, provider| {
            if args.len() != 2 || dims.len() != 2 {
                return Err(value_error(
                    "binary broadcast batcher expects exactly 2 operands",
                ));
            }
            let x_mapped = !dims[0].is_not_mapped();
            let y_mapped = !dims[1].is_not_mapped();
            if !x_mapped && !y_mapped {
                let sx = provider.shape(&args[0])?;
                let sy = provider.shape(&args[1])?;
                let (x_aligned, y_aligned) = if sx == sy {
                    (Arc::clone(&args[0]), Arc::clone(&args[1]))
                } else {
                    let target = broadcast_unbatched_shapes(&sx, &sy)?;
                    (
                        align_batched_operand(
                            parent,
                            Arc::clone(&args[0]),
                            false,
                            &sx,
                            &target,
                            provider,
                        )?,
                        align_batched_operand(
                            parent,
                            Arc::clone(&args[1]),
                            false,
                            &sy,
                            &target,
                            provider,
                        )?,
                    )
                };
                let out = batching::bind_batch_primitive_with_parent(
                    parent,
                    &prim_ref,
                    &[x_aligned, y_aligned],
                    params,
                    provider,
                )?;
                return Ok((out, vec![BatchDim::NotMapped]));
            }

            let x = match dims[0] {
                BatchDim::Axis(ax) => provider.moveaxis(parent, Arc::clone(&args[0]), ax, 0)?,
                _ => Arc::clone(&args[0]),
            };
            let y = match dims[1] {
                BatchDim::Axis(ax) => provider.moveaxis(parent, Arc::clone(&args[1]), ax, 0)?,
                _ => Arc::clone(&args[1]),
            };
            let sx = provider.shape(&x)?;
            let sy = provider.shape(&y)?;
            let x_unbatched = if x_mapped { &sx[1..] } else { &sx[..] };
            let y_unbatched = if y_mapped { &sy[1..] } else { &sy[..] };
            let target_unbatched = broadcast_unbatched_shapes(x_unbatched, y_unbatched)?;
            let mut target = Vec::with_capacity(1 + target_unbatched.len());
            target.push(axis_data.size);
            target.extend(target_unbatched);

            let x_aligned =
                align_batched_operand(parent, x, x_mapped, &sx, &target, provider)?;
            let y_aligned =
                align_batched_operand(parent, y, y_mapped, &sy, &target, provider)?;
            let out = batching::bind_batch_primitive_with_parent(
                parent,
                &prim_ref,
                &[x_aligned, y_aligned],
                params,
                provider,
            )?;
            Ok((out, vec![BatchDim::Axis(0)]))
        }),
    );
}

