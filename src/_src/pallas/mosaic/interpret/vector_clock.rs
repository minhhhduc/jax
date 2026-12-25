//! Exact translation of `jax/_src/pallas/mosaic/interpret/vector_clock.py`.

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

pub const MODULE_NAME: &str = "vector_clock";

/// Rust translation of `NpVectorClock`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NpVectorClock {
    pub clock: Vec<i32>,
}

impl NpVectorClock {
    pub fn new(vector_clock_size: usize) -> Self {
        Self {
            clock: vec![0; vector_clock_size],
        }
    }

    pub fn update(&mut self, other: &Self) {
        if other.clock.len() == 1 {
            let b = other.clock[0];
            for a in &mut self.clock {
                *a = (*a).max(b);
            }
        } else {
            for (a, &b) in self.clock.iter_mut().zip(other.clock.iter()) {
                *a = (*a).max(b);
            }
        }
    }

    pub fn lt(&self, other: &Self) -> bool {
        self.clock.len() == other.clock.len()
            && self.clock.iter().zip(&other.clock).all(|(a, b)| a <= b)
            && self.clock.iter().zip(&other.clock).any(|(a, b)| a < b)
    }

    pub fn ordered(&self, other: &Self) -> bool {
        self.lt(other) || other.lt(self)
    }

    pub fn inc(&mut self, position: usize) -> Result<(), CoreIrError> {
        if position >= self.clock.len() {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                format!("position {position} is out of range for clock {:?}", self.clock),
            )));
        }
        self.clock[position] += 1;
        Ok(())
    }
}
