//! Front-end contract for `jax/_src/tpu/linalg/stack.py`.

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

/// Bounded functional stack. RustTree leaves are represented by one cloned Rust
/// value; tree registration remains outside the native numerical boundary.
#[derive(Clone, Debug, PartialEq)]
pub struct Stack<T> {
    size: usize,
    data: Vec<T>,
}

impl<T: Clone> Stack<T> {
    pub fn create(capacity: usize, prototype: T) -> Self {
        Self {
            size: 0,
            data: vec![prototype; capacity],
        }
    }

    pub fn empty(&self) -> bool {
        self.size == 0
    }

    pub fn push(&self, element: T) -> Result<Self, CoreIrError> {
        if self.size == self.data.len() {
            return Err(value_error("Stack capacity exceeded"));
        }
        let mut next = self.clone();
        next.data[next.size] = element;
        next.size += 1;
        Ok(next)
    }

    pub fn pop(&self) -> Result<(T, Self), CoreIrError> {
        if self.empty() {
            return Err(value_error("Stack is empty"));
        }
        let mut next = self.clone();
        next.size -= 1;
        Ok((next.data[next.size].clone(), next))
    }

    pub fn flatten(&self) -> (usize, Vec<T>) {
        (self.size, self.data.clone())
    }

    pub fn unflatten(size: usize, data: Vec<T>) -> Result<Self, CoreIrError> {
        if size > data.len() {
            return Err(value_error("Stack size exceeds capacity"));
        }
        Ok(Self { size, data })
    }

    pub fn size(&self) -> usize {
        self.size
    }
}

/// Compatibility helper retained for existing row-major callers.
pub fn stack_flat(slices: &[&[f64]]) -> Vec<f64> {
    slices
        .iter()
        .flat_map(|slice| slice.iter().copied())
        .collect()
}
