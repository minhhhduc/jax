/// Report the largest absolute error and enforce each element's own bound.
pub fn check(
    pairs: impl Iterator<Item = (f64, f64)>,
    atol: Option<f64>,
    rtol: Option<f64>,
) -> Result<(), String> {
    let mut peak = (f64::default(), usize::default(), f64::INFINITY);
    let mut violation = None;
    for (i, (x, y)) in pairs.enumerate() {
        if x == y || (x.is_nan() && y.is_nan()) {
            continue;
        }
        let Some(epsilon) = atol.filter(|_| x.is_finite() && y.is_finite()) else {
            return Err(format!("[{i}] actual {x}, expected {y}"));
        };
        let error = (x - y).abs();
        let bound = epsilon + rtol.unwrap_or_default() * y.abs();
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
