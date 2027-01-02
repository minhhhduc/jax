/// Report the largest absolute error and enforce each element's own bound.
pub fn check(
    pairs: impl Iterator<Item = (f64, f64)>,
    atol: Option<f64>,
    rtol: Option<f64>,
) -> Result<(), String> {
    check_errors(pairs.enumerate().map(|(i, (x, y))| {
        if x == y || (x.is_nan() && y.is_nan()) {
            return Ok((f64::default(), f64::INFINITY));
        }
        let Some(epsilon) = atol.filter(|_| x.is_finite() && y.is_finite()) else {
            return Err(format!("[{i}] actual {x}, expected {y}"));
        };
        Ok(((x - y).abs(), epsilon + rtol.unwrap_or_default() * y.abs()))
    }))
}

pub fn check_errors(errors: impl Iterator<Item = Result<(f64, f64), String>>) -> Result<(), String> {
    let mut peak = (f64::default(), usize::default(), f64::INFINITY);
    let mut violation = None;
    for (i, pair) in errors.enumerate() {
        let (error, bound) = pair?;
        if error > peak.0 {
            peak = (error, i, bound);
        }
        if error >= bound {
            violation = Some((i, error, bound));
        }
    }
    let (max, index, epsilon) = peak;
    if max >= epsilon {
        return Err(format!("absmax {max} at [{index}] >= {epsilon}"));
    }
    if let Some((i, error, bound)) = violation {
        return Err(format!("absmax {max} at [{index}], error {error} at [{i}] >= {bound}"));
    }
    Ok(())
}
