//! Python-free Rust port of `examples/datasets.py` (synthetic batch iterator helpers).

use jax::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use ndarray::Array2;

pub const DATA_DIR: &str = "/tmp/jax_example_data/";
pub const MNIST_BASE_URL: &str = "https://storage.googleapis.com/cvdf-datasets/mnist/";
pub const MNIST_FILES: [&str; 4] = [
    "train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte.gz",
];

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

/// Flatten every dimension after the leading batch dimension.
pub fn partial_flatten(data: &[f32], shape: &[usize]) -> Result<(Vec<f32>, (usize, usize)), CoreIrError> {
    if shape.is_empty() {
        return Err(value_error("partial_flatten requires at least one dimension"));
    }
    let rows = shape[0];
    let cols = shape[1..].iter().copied().product::<usize>().max(1);
    if data.len() != rows.saturating_mul(cols) {
        return Err(value_error("data length does not match shape"));
    }
    let array = Array2::from_shape_vec((rows, cols), data.to_vec())
        .map_err(|_| value_error("data cannot be reshaped"))?;
    Ok((array.into_raw_vec_and_offset().0, (rows, cols)))
}

/// Create the source `x[:, None] == arange(k)` encoding.
pub fn one_hot(labels: &[usize], k: usize) -> Vec<f32> {
    labels
        .iter()
        .flat_map(|&label| (0..k).map(move |class| (label == class) as u8 as f32))
        .collect()
}

pub fn parse_labels(bytes: &[u8]) -> Result<Vec<u8>, CoreIrError> {
    if bytes.len() < 8 || u32::from_be_bytes(bytes[0..4].try_into().unwrap()) != 2049 {
        return Err(value_error("invalid MNIST label header"));
    }
    let count = u32::from_be_bytes(bytes[4..8].try_into().unwrap()) as usize;
    if bytes.len() < 8 + count {
        return Err(value_error("truncated MNIST label data"));
    }
    Ok(bytes[8..8 + count].to_vec())
}

pub fn parse_images(bytes: &[u8]) -> Result<(Vec<u8>, [usize; 3]), CoreIrError> {
    if bytes.len() < 16 || u32::from_be_bytes(bytes[0..4].try_into().unwrap()) != 2051 {
        return Err(value_error("invalid MNIST image header"));
    }
    let shape = [
        u32::from_be_bytes(bytes[4..8].try_into().unwrap()) as usize,
        u32::from_be_bytes(bytes[8..12].try_into().unwrap()) as usize,
        u32::from_be_bytes(bytes[12..16].try_into().unwrap()) as usize,
    ];
    let size = shape.iter().copied().try_fold(1usize, |size, dim| size.checked_mul(dim));
    let size = size.ok_or_else(|| value_error("MNIST image shape is too large"))?;
    if bytes.len() < 16 + size {
        return Err(value_error("truncated MNIST image data"));
    }
    Ok((bytes[16..16 + size].to_vec(), shape))
}

#[derive(Clone, Debug, PartialEq)]
pub struct MnistRaw {
    pub train_images: Vec<u8>,
    pub train_image_shape: [usize; 3],
    pub train_labels: Vec<u8>,
    pub test_images: Vec<u8>,
    pub test_image_shape: [usize; 3],
    pub test_labels: Vec<u8>,
}

pub fn mnist_raw_from_bytes(
    train_images: &[u8],
    train_labels: &[u8],
    test_images: &[u8],
    test_labels: &[u8],
) -> Result<MnistRaw, CoreIrError> {
    let (train_images, train_image_shape) = parse_images(train_images)?;
    let (test_images, test_image_shape) = parse_images(test_images)?;
    Ok(MnistRaw {
        train_images,
        train_image_shape,
        train_labels: parse_labels(train_labels)?,
        test_images,
        test_image_shape,
        test_labels: parse_labels(test_labels)?,
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct MnistDataset {
    pub train_images: Vec<f32>,
    pub train_labels: Vec<f32>,
    pub test_images: Vec<f32>,
    pub test_labels: Vec<f32>,
    pub train_image_shape: (usize, usize),
    pub test_image_shape: (usize, usize),
}

/// Convert already-parsed MNIST bytes to the source's flattened/unit-scaled form.
pub fn mnist_from_raw(raw: &MnistRaw, permute_train: bool) -> Result<MnistDataset, CoreIrError> {
    let flatten = |data: &[u8], shape: [usize; 3]| {
        let values: Vec<f32> = data.iter().map(|&value| value as f32 / 255.0).collect();
        partial_flatten(&values, &shape).map(|(values, shape)| (values, shape.1))
    };
    let (mut train_images, train_width) = flatten(&raw.train_images, raw.train_image_shape)?;
    let (test_images, test_width) = flatten(&raw.test_images, raw.test_image_shape)?;
    let mut train_labels = one_hot(
        &raw.train_labels.iter().map(|&label| label as usize).collect::<Vec<_>>(),
        10,
    );
    let test_labels = one_hot(
        &raw.test_labels.iter().map(|&label| label as usize).collect::<Vec<_>>(),
        10,
    );
    if permute_train {
        let rows = raw.train_labels.len();
        let mut order: Vec<usize> = (0..rows).collect();
        order.reverse();
        let reorder = |values: &mut Vec<f32>, width: usize| {
            let original = values.clone();
            for (row, &source) in order.iter().enumerate() {
                values[row * width..(row + 1) * width]
                    .copy_from_slice(&original[source * width..(source + 1) * width]);
            }
        };
        reorder(&mut train_images, train_width);
        reorder(&mut train_labels, 10);
    }
    Ok(MnistDataset {
        train_images,
        train_labels,
        test_images,
        test_labels,
        train_image_shape: (raw.train_image_shape[0], train_width),
        test_image_shape: (raw.test_image_shape[0], test_width),
    })
}

/// Generates `n` deterministic synthetic `(features, label)` samples.
pub fn synthetic_classification(n: usize, dim: usize, num_classes: usize) -> (Vec<f64>, Vec<usize>) {
    let mut x = Vec::with_capacity(n * dim);
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let cls = i % num_classes.max(1);
        y.push(cls);
        for d in 0..dim {
            x.push((i as f64 * 0.1 + d as f64 * 0.01 + cls as f64).sin());
        }
    }
    (x, y)
}

fn main() {
    let (x, y) = synthetic_classification(8, 4, 2);
    println!("datasets: x_len={}, y_len={}", x.len(), y.len());
}
