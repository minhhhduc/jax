//! Function-like macro facades for public `jax.numpy` APIs added in this slice.

#[macro_export]
macro_rules! logaddexp {
    ($x:expr, $y:expr $(,)?) => {{
        let x = $x;
        let y = $y;
        $crate::numpy::logaddexp(&x, &y)
    }};
}
pub use crate::logaddexp;
