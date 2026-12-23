//! Contract facade for `docs/notebooks/vmapped_log_probs.ipynb`.

pub use crate::_src::api::validate_vmap_axis_size;
pub use crate::nn::logsumexp;
pub use crate::random::{IMPL_NAME, KEY_SHAPE};

pub const NOTEBOOK_EXPORTS: &[&str] = &[
    "jax.vmap",
    "jax.jit",
    "jax.value_and_grad",
    "jax.random.split",
    "jax.random.normal",
    "jax.scipy.stats.norm.logpdf",
    "jax.numpy.dot",
    "jax.numpy.sum",
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NotebookContract {
    pub unbatched_log_prob: bool,
    pub explicit_batch_axis: bool,
    pub vmap_batching: bool,
    pub jit_staging: bool,
    pub value_and_grad: bool,
    pub static_shape_rng: bool,
    pub native_execution_boundary: bool,
}

pub const fn notebook_contract() -> NotebookContract {
    NotebookContract {
        unbatched_log_prob: true,
        explicit_batch_axis: true,
        vmap_batching: true,
        jit_staging: true,
        value_and_grad: true,
        static_shape_rng: true,
        native_execution_boundary: true,
    }
}

/// The notebook maps the leading beta axis and returns one value per beta.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VmapLogJointContract {
    pub beta_axis: usize,
    pub output_axis: usize,
}

impl VmapLogJointContract {
    pub const fn default() -> Self {
        Self { beta_axis: 0, output_axis: 0 }
    }

    pub fn validate_beta_batch(
        &self,
        beta_batch_sizes: &[usize],
        explicit_batch_size: Option<usize>,
    ) -> Result<usize, crate::_src::core::CoreIrError> {
        validate_vmap_axis_size(beta_batch_sizes, explicit_batch_size)
    }
}
