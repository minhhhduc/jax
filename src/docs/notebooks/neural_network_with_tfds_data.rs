//! Contract facade for `docs/notebooks/neural_network_with_tfds_data.ipynb`.

pub use crate::_src::api::validate_vmap_axis_size;
pub use crate::nn::{logsumexp, one_hot, relu};
pub use crate::random::{IMPL_NAME, KEY_SHAPE};

pub const DATA_DIR: &str = "/tmp/tfds";

pub const NOTEBOOK_EXPORTS: &[&str] = &[
    "jax.random.split",
    "jax.random.normal",
    "jax.vmap",
    "jax.jit",
    "jax.grad",
    "jax.nn.relu",
    "jax.scipy.special.logsumexp",
    "jax.nn.one_hot",
    "tensorflow_datasets.load",
    "tensorflow_datasets.as_numpy",
    "tf.data.Dataset.batch",
    "tf.data.Dataset.prefetch",
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NotebookContract {
    pub dense_layer_stack: bool,
    pub tfds_load_boundary: bool,
    pub dataset_as_numpy_boundary: bool,
    pub batch_prefetch: bool,
    pub jit_grad_update: bool,
    pub evaluation_contract: bool,
}

pub const fn notebook_contract() -> NotebookContract {
    NotebookContract {
        dense_layer_stack: true,
        tfds_load_boundary: true,
        dataset_as_numpy_boundary: true,
        batch_prefetch: true,
        jit_grad_update: true,
        evaluation_contract: true,
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DatasetShape {
    pub image_height: usize,
    pub image_width: usize,
    pub channels: usize,
    pub num_labels: usize,
}

impl DatasetShape {
    pub const fn new(
        image_height: usize,
        image_width: usize,
        channels: usize,
        num_labels: usize,
    ) -> Self {
        Self { image_height, image_width, channels, num_labels }
    }

    pub const fn pixels_per_image(self) -> usize {
        self.image_height * self.image_width * self.channels
    }
}
