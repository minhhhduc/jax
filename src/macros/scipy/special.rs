//! Function-like macro forwards for added `jax.scipy.special` APIs.

#[macro_export]
macro_rules! expit {
    ($x:expr $(,)?) => {{
        let x = $x;
        $crate::scipy::special::expit(&x)
    }};
}
pub use crate::expit;

#[macro_export]
macro_rules! logit {
    ($x:expr $(,)?) => {{
        let x = $x;
        $crate::scipy::special::logit(&x)
    }};
}
pub use crate::logit;
