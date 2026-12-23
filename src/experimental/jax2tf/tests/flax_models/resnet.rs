//! Contract metadata for the Flax ImageNet ResNet fixtures.

use crate::_src::core::CoreIrError;

use super::{unsupported, value_error};

pub const MODULE_NAME: &str = "resnet";
pub const SYMBOLS: &[&str] = &[
    "ResNetBlock", "BottleneckResNetBlock", "ResNet", "ResNet18", "ResNet34", "ResNet50",
    "ResNet101", "ResNet152", "ResNet200", "ResNet18Local", "_ResNet1", "_ResNet1Local",
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ResNetVariant {
    pub name: &'static str,
    pub stage_sizes: &'static [usize],
    pub bottleneck: bool,
    pub local_convolution: bool,
}

const S18: [usize; 4] = [2, 2, 2, 2];
const S34: [usize; 4] = [3, 4, 6, 3];
const S50: [usize; 4] = [3, 4, 6, 3];
const S101: [usize; 4] = [3, 4, 23, 3];
const S152: [usize; 4] = [3, 8, 36, 3];
const S200: [usize; 4] = [3, 24, 36, 3];
const S1: [usize; 1] = [1];

pub fn variant(name: &str) -> Option<ResNetVariant> {
    match name {
        "ResNet18" => Some(ResNetVariant { name: "ResNet18", stage_sizes: &S18, bottleneck: false, local_convolution: false }),
        "ResNet34" => Some(ResNetVariant { name: "ResNet34", stage_sizes: &S34, bottleneck: false, local_convolution: false }),
        "ResNet50" => Some(ResNetVariant { name: "ResNet50", stage_sizes: &S50, bottleneck: true, local_convolution: false }),
        "ResNet101" => Some(ResNetVariant { name: "ResNet101", stage_sizes: &S101, bottleneck: true, local_convolution: false }),
        "ResNet152" => Some(ResNetVariant { name: "ResNet152", stage_sizes: &S152, bottleneck: true, local_convolution: false }),
        "ResNet200" => Some(ResNetVariant { name: "ResNet200", stage_sizes: &S200, bottleneck: true, local_convolution: false }),
        "ResNet18Local" => Some(ResNetVariant { name: "ResNet18Local", stage_sizes: &S18, bottleneck: false, local_convolution: true }),
        "_ResNet1" => Some(ResNetVariant { name: "_ResNet1", stage_sizes: &S1, bottleneck: false, local_convolution: false }),
        "_ResNet1Local" => Some(ResNetVariant { name: "_ResNet1Local", stage_sizes: &S1, bottleneck: false, local_convolution: true }),
        _ => None,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ResNetConfig {
    pub stage_sizes: Vec<usize>,
    pub num_classes: usize,
    pub num_filters: usize,
    pub train: bool,
    pub variant: ResNetVariant,
}

pub fn validate(config: &ResNetConfig) -> Result<(), CoreIrError> {
    if config.stage_sizes.is_empty() || config.num_classes == 0 || config.num_filters == 0 {
        return Err(value_error("ResNet stage sizes, num_classes, and num_filters must be positive"));
    }
    Ok(())
}

pub fn run(_config: &ResNetConfig) -> Result<(), CoreIrError> {
    Err(unsupported("jax2tf.tests.flax_models.resnet Flax runtime"))
}
