//! Upstream `jax/scipy/stats` translation.

macro_rules! wrap_stats_ops {
    (
        $(
            $(#[$meta:meta])*
            $name:ident => $core:ident (
                $first:ident : $T0:ident
                $(, $arg:ident : $T:ident)*
                $(; $($extra:ident : $extra_ty:ty),* )?
            )
        ),* $(,)?
    ) => {
        $(
            $(#[$meta])*
            pub fn $name<
                $T0: crate::numpy::NumpyOperand + ?Sized,
                $($T: crate::numpy::NumpyOperand + ?Sized,)*
            >(
                $first: &$T0,
                $($arg: &$T,)*
                $($($extra: $extra_ty,)*)?
            ) -> $T0::Output {
                $T0::finish((|| {
                    $core(
                        &$first.core_value()?,
                        $(&$arg.core_value()?,)*
                        $($($extra,)*)?
                    )
                })())
            }
        )*
    };
}
pub(crate) use wrap_stats_ops;

pub mod bernoulli;
pub mod beta;
pub mod betabinom;
pub mod binom;
pub mod cauchy;
pub mod chi2;
pub mod core;
pub mod dirichlet;
pub mod expon;
pub mod gamma;
pub mod gennorm;
pub mod geom;
pub mod gumbel_l;
pub mod gumbel_r;
pub mod kde;
pub mod laplace;
pub mod logistic;
pub mod multinomial;
pub mod multivariate_normal;
pub mod nbinom;
pub mod norm;
pub mod pareto;
pub mod poisson;
pub mod t;
pub mod truncnorm;
pub mod uniform;
pub mod vonmises;
pub mod wrapcauchy;

pub use core::{mode, rankdata, sem};
#[allow(non_camel_case_types)]
pub use kde::GaussianKde as gaussian_kde;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::_src::core::{CoreIrError, CoreIrValue};
    use crate::numpy as jnp;

    #[test]
    fn scipy_stats_array_wrappers_smoke_all_modules() {
        let zero = jnp::array(0.0f32);
        let one = jnp::array(1.0f32);
        let two = jnp::array(2.0f32);
        let half = jnp::array(0.5f32);
        let x = jnp::array([0.2f32, 0.5, 0.8]);
        let x_pos = jnp::array([0.5f32, 1.5, 2.5]);
        let x_gt1 = jnp::array([1.5f32, 2.5, 3.5]);
        let k01 = jnp::array([0.0f32, 1.0]);
        let k12 = jnp::array([1.0f32, 2.0]);
        let n5 = jnp::array(5.0f32);

        // bernoulli (4)
        assert_eq!(bernoulli::logpmf(&k01, &half, &zero).shape(), vec![2]);
        assert_eq!(bernoulli::pmf(&k01, &half, &zero).shape(), vec![2]);
        assert_eq!(bernoulli::cdf(&k01, &half).shape(), vec![2]);
        assert_eq!(bernoulli::ppf(&x, &half).shape(), vec![3]);

        // beta (6)
        assert_eq!(beta::logpdf(&x, &two, &two, &zero, &one).shape(), vec![3]);
        assert_eq!(beta::pdf(&x, &two, &two, &zero, &one).shape(), vec![3]);
        assert_eq!(beta::cdf(&x, &two, &two, &zero, &one).shape(), vec![3]);
        assert_eq!(beta::logcdf(&x, &two, &two, &zero, &one).shape(), vec![3]);
        assert_eq!(beta::sf(&x, &two, &two, &zero, &one).shape(), vec![3]);
        assert_eq!(beta::logsf(&x, &two, &two, &zero, &one).shape(), vec![3]);

        // betabinom (2) & binom (2)
        assert_eq!(betabinom::logpmf(&k12, &n5, &two, &two, &zero).shape(), vec![2]);
        assert_eq!(betabinom::pmf(&k12, &n5, &two, &two, &zero).shape(), vec![2]);
        assert_eq!(binom::logpmf(&k12, &n5, &half, &zero).shape(), vec![2]);
        assert_eq!(binom::pmf(&k12, &n5, &half, &zero).shape(), vec![2]);

        // cauchy (8)
        assert_eq!(cauchy::logpdf(&x, &zero, &one).shape(), vec![3]);
        assert_eq!(cauchy::pdf(&x, &zero, &one).shape(), vec![3]);
        assert_eq!(cauchy::cdf(&x, &zero, &one).shape(), vec![3]);
        assert_eq!(cauchy::logcdf(&x, &zero, &one).shape(), vec![3]);
        assert_eq!(cauchy::sf(&x, &zero, &one).shape(), vec![3]);
        assert_eq!(cauchy::logsf(&x, &zero, &one).shape(), vec![3]);
        assert_eq!(cauchy::isf(&x, &zero, &one).shape(), vec![3]);
        assert_eq!(cauchy::ppf(&x, &zero, &one).shape(), vec![3]);

        // chi2 (6)
        assert_eq!(chi2::logpdf(&x_pos, &two, &zero, &one).shape(), vec![3]);
        assert_eq!(chi2::pdf(&x_pos, &two, &zero, &one).shape(), vec![3]);
        assert_eq!(chi2::cdf(&x_pos, &two, &zero, &one).shape(), vec![3]);
        assert_eq!(chi2::logcdf(&x_pos, &two, &zero, &one).shape(), vec![3]);
        assert_eq!(chi2::sf(&x_pos, &two, &zero, &one).shape(), vec![3]);
        assert_eq!(chi2::logsf(&x_pos, &two, &zero, &one).shape(), vec![3]);

        // core (4)
        let perm = jnp::array([2i32, 0, 1]);
        assert_eq!(core::invert_permutation(&perm).shape(), vec![3]);
        assert_eq!(rankdata(&x, "average", None).shape(), vec![3]);
        let mode_res: core::ModeResult<crate::Array> =
            mode(&jnp::array([1.0f32, 2.0, 2.0]), Some(0), "propagate", false);
        assert_eq!(mode_res.mode.shape(), Vec::<usize>::new());
        assert_eq!(mode_res.count.shape(), Vec::<usize>::new());
        let mode_keep = mode(&jnp::array([1.0f32, 2.0, 2.0]), Some(0), "propagate", true);
        assert_eq!(mode_keep.mode.shape(), vec![1]);
        assert_eq!(mode_keep.count.shape(), vec![1]);
        assert_eq!(sem(&x_pos, None, 1.0, "propagate", false).shape(), Vec::<usize>::new());

        // dirichlet (2)
        let simplex = jnp::array([0.3f32, 0.7]);
        let alpha = jnp::array([2.0f32, 3.0]);
        assert_eq!(dirichlet::logpdf(&simplex, &alpha).shape(), Vec::<usize>::new());
        assert_eq!(dirichlet::pdf(&simplex, &alpha).shape(), Vec::<usize>::new());

        // expon (7)
        assert_eq!(expon::logpdf(&x_pos, &zero, &one).shape(), vec![3]);
        assert_eq!(expon::pdf(&x_pos, &zero, &one).shape(), vec![3]);
        assert_eq!(expon::cdf(&x_pos, &zero, &one).shape(), vec![3]);
        assert_eq!(expon::logcdf(&x_pos, &zero, &one).shape(), vec![3]);
        assert_eq!(expon::logsf(&x_pos, &zero, &one).shape(), vec![3]);
        assert_eq!(expon::sf(&x_pos, &zero, &one).shape(), vec![3]);
        assert_eq!(expon::ppf(&x, &zero, &one).shape(), vec![3]);

        // gamma (6)
        assert_eq!(gamma::logpdf(&x_pos, &two, &zero, &one).shape(), vec![3]);
        assert_eq!(gamma::pdf(&x_pos, &two, &zero, &one).shape(), vec![3]);
        assert_eq!(gamma::cdf(&x_pos, &two, &zero, &one).shape(), vec![3]);
        assert_eq!(gamma::logcdf(&x_pos, &two, &zero, &one).shape(), vec![3]);
        assert_eq!(gamma::sf(&x_pos, &two, &zero, &one).shape(), vec![3]);
        assert_eq!(gamma::logsf(&x_pos, &two, &zero, &one).shape(), vec![3]);

        // gennorm (3) & geom (2)
        assert_eq!(gennorm::logpdf(&x, &two).shape(), vec![3]);
        assert_eq!(gennorm::cdf(&x, &two).shape(), vec![3]);
        assert_eq!(gennorm::pdf(&x, &two).shape(), vec![3]);
        assert_eq!(geom::logpmf(&k12, &half, &zero).shape(), vec![2]);
        assert_eq!(geom::pmf(&k12, &half, &zero).shape(), vec![2]);

        // gumbel_l (7) & gumbel_r (7)
        assert_eq!(gumbel_l::logpdf(&x, &zero, &one).shape(), vec![3]);
        assert_eq!(gumbel_l::pdf(&x, &zero, &one).shape(), vec![3]);
        assert_eq!(gumbel_l::logcdf(&x, &zero, &one).shape(), vec![3]);
        assert_eq!(gumbel_l::cdf(&x, &zero, &one).shape(), vec![3]);
        assert_eq!(gumbel_l::ppf(&x, &zero, &one).shape(), vec![3]);
        assert_eq!(gumbel_l::logsf(&x, &zero, &one).shape(), vec![3]);
        assert_eq!(gumbel_l::sf(&x, &zero, &one).shape(), vec![3]);
        assert_eq!(gumbel_r::logpdf(&x, &zero, &one).shape(), vec![3]);
        assert_eq!(gumbel_r::pdf(&x, &zero, &one).shape(), vec![3]);
        assert_eq!(gumbel_r::logcdf(&x, &zero, &one).shape(), vec![3]);
        assert_eq!(gumbel_r::cdf(&x, &zero, &one).shape(), vec![3]);
        assert_eq!(gumbel_r::ppf(&x, &zero, &one).shape(), vec![3]);
        assert_eq!(gumbel_r::sf(&x, &zero, &one).shape(), vec![3]);
        assert_eq!(gumbel_r::logsf(&x, &zero, &one).shape(), vec![3]);

        // laplace (3) & logistic (6)
        assert_eq!(laplace::logpdf(&x, &zero, &one).shape(), vec![3]);
        assert_eq!(laplace::pdf(&x, &zero, &one).shape(), vec![3]);
        assert_eq!(laplace::cdf(&x, &zero, &one).shape(), vec![3]);
        assert_eq!(logistic::logpdf(&x, &zero, &one).shape(), vec![3]);
        assert_eq!(logistic::pdf(&x, &zero, &one).shape(), vec![3]);
        assert_eq!(logistic::cdf(&x, &zero, &one).shape(), vec![3]);
        assert_eq!(logistic::sf(&x, &zero, &one).shape(), vec![3]);
        assert_eq!(logistic::ppf(&x, &zero, &one).shape(), vec![3]);
        assert_eq!(logistic::isf(&x, &zero, &one).shape(), vec![3]);

        // multinomial (2), multivariate_normal (2), nbinom (2)
        let counts = jnp::array([2i32, 3]);
        let n5_i32 = jnp::array(5i32);
        let probs = jnp::array([0.4f32, 0.6]);
        assert_eq!(multinomial::logpmf(&counts, &n5_i32, &probs).shape(), Vec::<usize>::new());
        assert_eq!(multinomial::pmf(&counts, &n5_i32, &probs).shape(), Vec::<usize>::new());
        let mvn_x = jnp::array([0.0f32, 0.0]);
        let mvn_mean = jnp::array([0.0f32, 0.0]);
        let mvn_cov = jnp::array([[1.0f32, 0.0], [0.0, 1.0]]);
        assert_eq!(
            multivariate_normal::logpdf(&mvn_x, &mvn_mean, &mvn_cov, false).shape(),
            Vec::<usize>::new()
        );
        assert_eq!(
            multivariate_normal::pdf(&mvn_x, &mvn_mean, &mvn_cov).shape(),
            Vec::<usize>::new()
        );
        assert_eq!(nbinom::logpmf(&k12, &n5, &half, &zero).shape(), vec![2]);
        assert_eq!(nbinom::pmf(&k12, &n5, &half, &zero).shape(), vec![2]);

        // norm (8)
        assert_eq!(norm::logpdf(&x, &zero, &one).shape(), vec![3]);
        assert_eq!(norm::pdf(&x, &zero, &one).shape(), vec![3]);
        assert_eq!(norm::cdf(&x, &zero, &one).shape(), vec![3]);
        assert_eq!(norm::logcdf(&x, &zero, &one).shape(), vec![3]);
        assert_eq!(norm::ppf(&x, &zero, &one).shape(), vec![3]);
        assert_eq!(norm::logsf(&x, &zero, &one).shape(), vec![3]);
        assert_eq!(norm::sf(&x, &zero, &one).shape(), vec![3]);
        assert_eq!(norm::isf(&x, &zero, &one).shape(), vec![3]);

        // pareto (7) & poisson (4)
        assert_eq!(pareto::logpdf(&x_gt1, &two, &zero, &one).shape(), vec![3]);
        assert_eq!(pareto::pdf(&x_gt1, &two, &zero, &one).shape(), vec![3]);
        assert_eq!(pareto::cdf(&x_gt1, &two, &zero, &one).shape(), vec![3]);
        assert_eq!(pareto::logcdf(&x_gt1, &two, &zero, &one).shape(), vec![3]);
        assert_eq!(pareto::logsf(&x_gt1, &two, &zero, &one).shape(), vec![3]);
        assert_eq!(pareto::sf(&x_gt1, &two, &zero, &one).shape(), vec![3]);
        assert_eq!(pareto::ppf(&x, &two, &zero, &one).shape(), vec![3]);
        assert_eq!(poisson::logpmf(&k12, &two, &zero).shape(), vec![2]);
        assert_eq!(poisson::pmf(&k12, &two, &zero).shape(), vec![2]);
        assert_eq!(poisson::cdf(&k12, &two, &zero).shape(), vec![2]);
        assert_eq!(poisson::entropy(&two, &zero).shape(), Vec::<usize>::new());

        // t (2), truncnorm (6), uniform (4), vonmises (2), wrapcauchy (2)
        assert_eq!(t::logpdf(&x, &two, &zero, &one).shape(), vec![3]);
        assert_eq!(t::pdf(&x, &two, &zero, &one).shape(), vec![3]);
        assert_eq!(truncnorm::logpdf(&x, &zero, &one, &zero, &one).shape(), vec![3]);
        assert_eq!(truncnorm::pdf(&x, &zero, &one, &zero, &one).shape(), vec![3]);
        assert_eq!(truncnorm::logcdf(&x, &zero, &one, &zero, &one).shape(), vec![3]);
        assert_eq!(truncnorm::cdf(&x, &zero, &one, &zero, &one).shape(), vec![3]);
        assert_eq!(truncnorm::logsf(&x, &zero, &one, &zero, &one).shape(), vec![3]);
        assert_eq!(truncnorm::sf(&x, &zero, &one, &zero, &one).shape(), vec![3]);
        assert_eq!(uniform::logpdf(&x, &zero, &one).shape(), vec![3]);
        assert_eq!(uniform::pdf(&x, &zero, &one).shape(), vec![3]);
        assert_eq!(uniform::cdf(&x, &zero, &one).shape(), vec![3]);
        assert_eq!(uniform::ppf(&x, &zero, &one).shape(), vec![3]);
        assert_eq!(vonmises::logpdf(&x, &two).shape(), vec![3]);
        assert_eq!(vonmises::pdf(&x, &two).shape(), vec![3]);
        assert_eq!(wrapcauchy::logpdf(&x, &half).shape(), vec![3]);
        assert_eq!(wrapcauchy::pdf(&x, &half).shape(), vec![3]);

        // Higher-ranked fn-pointer backwards compatibility for &CoreIrValue.
        let _f_norm: for<'a, 'b, 'c> fn(
            &'a CoreIrValue,
            &'b CoreIrValue,
            &'c CoreIrValue,
        ) -> Result<CoreIrValue, CoreIrError> = norm::pdf;
        let _f_mode: for<'a, 'b> fn(
            &'a CoreIrValue,
            Option<isize>,
            &'b str,
            bool,
        ) -> Result<core::ModeResult, CoreIrError> = mode;
        let _f_rank: for<'a, 'b> fn(
            &'a CoreIrValue,
            &'b str,
            Option<isize>,
        ) -> Result<CoreIrValue, CoreIrError> = rankdata;
    }
}
