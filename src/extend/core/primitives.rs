//! Port of `jax/extend/core/primitives.py`.

use std::sync::LazyLock;

pub use crate::_src::ad_checkpoint::{name_p, remat_p};
pub use crate::_src::ad_util::{add_jaxvals_p, stop_gradient_p};
pub use crate::_src::core::Primitive;
pub use crate::_src::interpreters::ad::custom_lin_p;
pub use crate::_src::lax::eval_jaxpr::{create_call_primitive, register_call_primitive_rules};
pub use crate::lax::*;

macro_rules! contract_primitive {
    ($function:ident, $storage:ident, $name:literal, $call_primitive:expr) => {
        static $storage: LazyLock<Primitive> = LazyLock::new(|| {
            let primitive = Primitive::new($name);
            primitive.set_call_primitive($call_primitive);
            primitive
        });

        /// Frontend primitive descriptor; native lowering remains provider-owned.
        pub fn $function() -> &'static Primitive {
            &$storage
        }
    };
}

// These source primitives have no Rust-native kernel in this layer. Their
// identity and descriptor metadata are still required by tracing frontends.
contract_primitive!(call_p, CALL_P, "call", true);
contract_primitive!(closed_call_p, CLOSED_CALL_P, "closed_call", true);
contract_primitive!(
    custom_jvp_call_p,
    CUSTOM_JVP_CALL_P,
    "custom_jvp_call",
    true
);
contract_primitive!(
    custom_vjp_call_p,
    CUSTOM_VJP_CALL_P,
    "custom_vjp_call",
    true
);
contract_primitive!(device_put_p, DEVICE_PUT_P, "device_put", false);
contract_primitive!(jit_p, JIT_P, "jit", false);
contract_primitive!(
    sharding_constraint_p,
    SHARDING_CONSTRAINT_P,
    "sharding_constraint",
    false
);

/// Source primitive names imported by `jax/extend/core/primitives.py`.
pub const PRIMITIVES_PUBLIC_EXPORTS: &[&str] = &[
    "name_p",
    "remat_p",
    "stop_gradient_p",
    "call_p",
    "closed_call_p",
    "create_call_primitive",
    "eval_jaxpr_transpose",
    "register_call_primitive_rules",
    "custom_jvp_call_p",
    "custom_vjp_call_p",
    "device_put_p",
    "add_jaxvals_p",
    "custom_lin_p",
    "jit_p",
    "sharding_constraint_p",
    "empty2_p",
    "cholesky_p",
    "eig_p",
    "eigh_p",
    "hessenberg_p",
    "lu_p",
    "householder_product_p",
    "qr_p",
    "svd_p",
    "triangular_solve_p",
    "tridiagonal_p",
    "tridiagonal_solve_p",
    "schur_p",
    "random_bits_p",
    "random_fold_in_p",
    "random_seed_p",
    "random_split_p",
    "threefry2x32_p",
    "random_gamma_p",
    "get_p",
    "swap_p",
];

pub fn has_primitive_export(name: &str) -> bool {
    PRIMITIVES_PUBLIC_EXPORTS.contains(&name) || crate::lax::has_lax_export(name)
}
