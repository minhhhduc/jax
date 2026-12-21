//! Port of `jax/_src/random/stateful_rng.py`.
use super::core::uniform_f64;
use super::prng::PrngKey;

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

fn shape_size(shape: &[usize]) -> Result<usize, CoreIrError> {
    shape.iter().try_fold(1usize, |size, &dim| {
        size.checked_mul(dim)
            .ok_or_else(|| value_error("random shape is too large"))
    })
}

/// Rust equivalent of NumPy's broadcast-shape handling used by the source API.
pub fn canonicalize_size(
    size: Option<&[usize]>,
    argument_shapes: &[&[usize]],
) -> Result<Vec<usize>, CoreIrError> {
    if let Some(size) = size {
        return Ok(size.to_vec());
    }
    let rank = argument_shapes
        .iter()
        .map(|shape| shape.len())
        .max()
        .unwrap_or(0);
    let mut result = vec![1; rank];
    for shape in argument_shapes {
        for (offset, &dim) in shape.iter().rev().enumerate() {
            let slot = rank - offset - 1;
            if result[slot] != 1 && dim != 1 && result[slot] != dim {
                return Err(value_error(format!(
                    "operands could not be broadcast together with shapes {:?} and {:?}",
                    result, shape
                )));
            }
            if result[slot] == 1 {
                result[slot] = dim;
            }
        }
    }
    Ok(result)
}

#[derive(Debug, Clone)]
pub struct StatefulRng {
    base_key: PrngKey,
    counter: u32,
}

impl StatefulRng {
    pub fn new(seed: u64) -> Self {
        Self {
            base_key: PrngKey::from_seed(seed),
            counter: 0,
        }
    }

    /// Generate keys from `fold_in(base_key, counter)` and advance the ref state.
    pub fn key(&mut self, shape: &[usize]) -> Result<Vec<PrngKey>, CoreIrError> {
        let key = self.base_key.fold_in(self.counter);
        self.counter = self
            .counter
            .checked_add(1)
            .ok_or_else(|| value_error("stateful PRNG counter overflow"))?;
        let count = if shape.is_empty() {
            1
        } else {
            shape_size(shape)?
        };
        Ok(if shape.is_empty() {
            vec![key]
        } else {
            key.split(count)
        })
    }

    pub fn random(&mut self, size: Option<&[usize]>) -> Result<Vec<f64>, CoreIrError> {
        let shape = canonicalize_size(size, &[])?;
        let count = shape_size(&shape)?;
        Ok(uniform_f64(self.key(&[])?.pop().unwrap(), count, 0.0, 1.0))
    }

    pub fn uniform(
        &mut self,
        low: f64,
        high: f64,
        size: Option<&[usize]>,
    ) -> Result<Vec<f64>, CoreIrError> {
        let shape = canonicalize_size(size, &[])?;
        let count = shape_size(&shape)?;
        Ok(uniform_f64(self.key(&[])?.pop().unwrap(), count, low, high))
    }

    pub fn split(&mut self, num: usize) -> Result<Vec<Self>, CoreIrError> {
        self.key(&[num])?
            .into_iter()
            .map(|key| {
                Ok(Self {
                    base_key: key,
                    counter: 0,
                })
            })
            .collect()
    }

    pub fn spawn(&mut self, n_children: usize) -> Result<Vec<Self>, CoreIrError> {
        self.split(n_children)
    }

    pub fn next_key(&mut self) -> PrngKey {
        self.key(&[]).expect("stateful PRNG counter overflow")[0]
    }
}
