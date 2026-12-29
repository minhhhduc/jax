//! Array-facing wrappers over the existing NumPy and tracing implementations.
//! Split into cohesive submodules per R-26.

mod aliases;
mod elementwise;
mod operands;
mod ops;

pub use aliases::*;
pub use elementwise::*;
pub use operands::*;
pub use ops::*;

#[cfg(test)]
mod tests;
