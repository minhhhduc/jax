//! Bounded arithmetic helpers from `jax._src.mesh_utils`.
//!
//! The mesh module's host-array and assignment helpers remain outside this
//! slice.  This module currently ports only the pure prime-factor helper.

use num_bigint::BigInt;

use super::core::{SourceError, SourceErrorClass};

/// Return the sorted prime factors of a positive arbitrary-precision integer.
///
/// This is the Rust typed-integer adaptation of the source `x: int` boundary.
/// It deliberately retains the source trial-division order and multiplicity;
/// no narrowing or algorithm-specific optimization is introduced.
pub fn _get_prime_factors(mut x: BigInt) -> Result<Vec<BigInt>, SourceError> {
    if x <= BigInt::from(0_u8) {
        return Err(SourceError::new(SourceErrorClass::AssertionError, ""));
    }

    let mut factors = Vec::new();
    let mut prime = BigInt::from(2_u8);
    while &prime * &prime <= x {
        while &x % &prime == BigInt::from(0_u8) {
            factors.push(prime.clone());
            x /= &prime;
        }
        prime += 1_u8;
    }
    if x > BigInt::from(1_u8) {
        factors.push(x);
    }
    Ok(factors)
}
