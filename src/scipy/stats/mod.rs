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
