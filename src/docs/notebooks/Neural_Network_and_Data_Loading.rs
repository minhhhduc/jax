//! Contract facade for `docs/notebooks/Neural_Network_and_Data_Loading.ipynb`.

pub use crate::_src::api::validate_vmap_axis_size;
pub use crate::nn::{logsumexp, one_hot, relu};
pub use crate::random::{IMPL_NAME, KEY_SHAPE};

pub const NOTEBOOK_EXPORTS: &[&str] = &[
    "jax.random.split",
    "jax.random.normal",
    "jax.vmap",
    "jax.jit",
    "jax.grad",
    "jax.nn.relu",
    "jax.scipy.special.logsumexp",
    "jax.nn.one_hot",
    "torch.utils.data.DataLoader",
    "torchvision.datasets.MNIST",
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NotebookContract {
    pub dense_layer_stack: bool,
    pub batched_prediction: bool,
    pub relu_activation: bool,
    pub logsumexp_normalization: bool,
    pub one_hot_targets: bool,
    pub jit_grad_update: bool,
    pub data_loader_boundary: bool,
}

pub const fn notebook_contract() -> NotebookContract {
    NotebookContract {
        dense_layer_stack: true,
        batched_prediction: true,
        relu_activation: true,
        logsumexp_normalization: true,
        one_hot_targets: true,
        jit_grad_update: true,
        data_loader_boundary: true,
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DenseLayerShape {
    pub input_features: usize,
    pub output_features: usize,
}

impl DenseLayerShape {
    pub const fn new(input_features: usize, output_features: usize) -> Self {
        Self { input_features, output_features }
    }

    pub const fn weight_shape(self) -> [usize; 2] {
        [self.output_features, self.input_features]
    }

    pub const fn bias_shape(self) -> [usize; 1] {
        [self.output_features]
    }
}
