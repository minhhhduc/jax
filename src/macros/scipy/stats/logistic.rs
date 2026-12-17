//! Function-like macro forwards for `jax.scipy.stats.logistic`.

#[macro_export]
macro_rules! logistic_logpdf {
    ($x:expr $(,)?) => {{
        let x = $x;
        let loc = $crate::_src::scipy::stats::logistic::default_integer(0);
        let scale = $crate::_src::scipy::stats::logistic::default_integer(1);
        $crate::scipy::stats::logistic::logpdf(&x, &loc, &scale)
    }};
    ($x:expr, $loc:expr $(,)?) => {{
        let x = $x;
        let loc = $loc;
        let scale = $crate::_src::scipy::stats::logistic::default_integer(1);
        $crate::scipy::stats::logistic::logpdf(&x, &loc, &scale)
    }};
    ($x:expr, $loc:expr, $scale:expr $(,)?) => {{
        let x = $x;
        let loc = $loc;
        let scale = $scale;
        $crate::scipy::stats::logistic::logpdf(&x, &loc, &scale)
    }};
}
pub use crate::logistic_logpdf;
pub use crate::logistic_logpdf as logpdf;

#[macro_export]
macro_rules! logistic_pdf {
    ($x:expr $(,)?) => {{
        let x = $x;
        let loc = $crate::_src::scipy::stats::logistic::default_integer(0);
        let scale = $crate::_src::scipy::stats::logistic::default_integer(1);
        $crate::scipy::stats::logistic::pdf(&x, &loc, &scale)
    }};
    ($x:expr, $loc:expr $(,)?) => {{
        let x = $x;
        let loc = $loc;
        let scale = $crate::_src::scipy::stats::logistic::default_integer(1);
        $crate::scipy::stats::logistic::pdf(&x, &loc, &scale)
    }};
    ($x:expr, $loc:expr, $scale:expr $(,)?) => {{
        let x = $x;
        let loc = $loc;
        let scale = $scale;
        $crate::scipy::stats::logistic::pdf(&x, &loc, &scale)
    }};
}
pub use crate::logistic_pdf;
pub use crate::logistic_pdf as pdf;

#[macro_export]
macro_rules! logistic_cdf {
    ($x:expr $(,)?) => {{
        let x = $x;
        let loc = $crate::_src::scipy::stats::logistic::default_integer(0);
        let scale = $crate::_src::scipy::stats::logistic::default_integer(1);
        $crate::scipy::stats::logistic::cdf(&x, &loc, &scale)
    }};
    ($x:expr, $loc:expr $(,)?) => {{
        let x = $x;
        let loc = $loc;
        let scale = $crate::_src::scipy::stats::logistic::default_integer(1);
        $crate::scipy::stats::logistic::cdf(&x, &loc, &scale)
    }};
    ($x:expr, $loc:expr, $scale:expr $(,)?) => {{
        let x = $x;
        let loc = $loc;
        let scale = $scale;
        $crate::scipy::stats::logistic::cdf(&x, &loc, &scale)
    }};
}
pub use crate::logistic_cdf;
pub use crate::logistic_cdf as cdf;

#[macro_export]
macro_rules! logistic_sf {
    ($x:expr $(,)?) => {{
        let x = $x;
        let loc = $crate::_src::scipy::stats::logistic::default_integer(0);
        let scale = $crate::_src::scipy::stats::logistic::default_integer(1);
        $crate::scipy::stats::logistic::sf(&x, &loc, &scale)
    }};
    ($x:expr, $loc:expr $(,)?) => {{
        let x = $x;
        let loc = $loc;
        let scale = $crate::_src::scipy::stats::logistic::default_integer(1);
        $crate::scipy::stats::logistic::sf(&x, &loc, &scale)
    }};
    ($x:expr, $loc:expr, $scale:expr $(,)?) => {{
        let x = $x;
        let loc = $loc;
        let scale = $scale;
        $crate::scipy::stats::logistic::sf(&x, &loc, &scale)
    }};
}
pub use crate::logistic_sf;
pub use crate::logistic_sf as sf;

#[macro_export]
macro_rules! logistic_ppf {
    ($x:expr $(,)?) => {{
        let x = $x;
        let loc = $crate::_src::scipy::stats::logistic::default_integer(0);
        let scale = $crate::_src::scipy::stats::logistic::default_integer(1);
        $crate::scipy::stats::logistic::ppf(&x, &loc, &scale)
    }};
    ($x:expr, $loc:expr $(,)?) => {{
        let x = $x;
        let loc = $loc;
        let scale = $crate::_src::scipy::stats::logistic::default_integer(1);
        $crate::scipy::stats::logistic::ppf(&x, &loc, &scale)
    }};
    ($x:expr, $loc:expr, $scale:expr $(,)?) => {{
        let x = $x;
        let loc = $loc;
        let scale = $scale;
        $crate::scipy::stats::logistic::ppf(&x, &loc, &scale)
    }};
}
pub use crate::logistic_ppf;
pub use crate::logistic_ppf as ppf;

#[macro_export]
macro_rules! logistic_isf {
    ($x:expr $(,)?) => {{
        let x = $x;
        let loc = $crate::_src::scipy::stats::logistic::default_integer(0);
        let scale = $crate::_src::scipy::stats::logistic::default_integer(1);
        $crate::scipy::stats::logistic::isf(&x, &loc, &scale)
    }};
    ($x:expr, $loc:expr $(,)?) => {{
        let x = $x;
        let loc = $loc;
        let scale = $crate::_src::scipy::stats::logistic::default_integer(1);
        $crate::scipy::stats::logistic::isf(&x, &loc, &scale)
    }};
    ($x:expr, $loc:expr, $scale:expr $(,)?) => {{
        let x = $x;
        let loc = $loc;
        let scale = $scale;
        $crate::scipy::stats::logistic::isf(&x, &loc, &scale)
    }};
}
pub use crate::logistic_isf;
pub use crate::logistic_isf as isf;
