#[path = "common/numeric.rs"]
mod numeric;

use jax::_src::{dtypes::DType, numpy::reductions as r};
use numeric::{float, mode, run_group};

#[test]
fn reductions_match_jax() {
    run_group(&format!("reduce_{}_", mode()), |x, s| {
        let axes: Option<Vec<isize>> = serde_json::from_value(s["axis"].clone()).unwrap();
        let axis = axes.as_deref();
        let keep = s["keepdims"].as_bool().unwrap_or_default();
        let dtype = s["out_dtype"].as_str().map(|v| DType::parse(v).unwrap());
        let ddof = || float(&s["ddof"]);
        match s["op"].as_str().unwrap() {
            "sum" => r::sum(x, axis, keep),
            "prod" => r::prod(x, axis, keep),
            "mean" => r::mean(x, axis, keep),
            "min" => r::min(x, axis, keep),
            "max" => r::max(x, axis, keep),
            "ptp" => r::ptp(x, axis, keep),
            "any" => r::any(x, axis, keep),
            "all" => r::all(x, axis, keep),
            "count_nonzero" => r::count_nonzero(x, axis, keep),
            "nansum" => r::nansum(x, axis, keep),
            "nanprod" => r::nanprod(x, axis, keep),
            "nanmax" => r::nanmax(x, axis, keep),
            "nanmin" => r::nanmin(x, axis, keep),
            "nanmean" => r::nanmean(x, axis, keep),
            "std" => r::std(x, axis, ddof(), keep),
            "var" => r::var(x, axis, ddof(), keep),
            "nanvar" => r::nanvar(x, axis, ddof(), keep),
            "nanstd" => r::nanstd(x, axis, ddof(), keep),
            "cumsum" => r::cumsum(x, None, dtype),
            "cumprod" => r::cumprod(x, None, dtype),
            "nancumsum" => r::nancumsum(x, None),
            "nancumprod" => r::nancumprod(x, None),
            "quantile" => r::quantile(x, float(&s["q"]), false),
            "nanpercentile" => r::percentile(x, float(&s["q"]), true),
            "median" => r::median(x),
            "nanmedian" => r::nanmedian(x),
            op => panic!("unhandled reduction {op}"),
        }
    });
}
