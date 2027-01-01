/// Report the largest absolute error and enforce each element's own bound.
pub fn check(
    pairs: impl Iterator<Item = (f64, f64)>,
    atol: Option<f64>,
    rtol: Option<f64>,
) -> Result<(), String> {
    let mut peak = (f64::default(), usize::default());
    let mut violation = None;
    for (i, (x, y)) in pairs.enumerate() {
        if x == y || (x.is_nan() && y.is_nan()) {
            continue;
        }
        let Some(epsilon) = atol.filter(|_| x.is_finite() && y.is_finite()) else {
            return Err(format!("[{i}] actual {x}, expected {y}"));
        };
        let error = (x - y).abs();
        if error > peak.0 {
            peak = (error, i);
        }
        if let Some(relative) = rtol {
            let bound = epsilon + relative * y.abs();
            if error >= bound {
                violation = Some((i, error, bound));
            }
        }
    }
    let (max, index) = peak;
    if let Some((i, error, bound)) = violation {
        return Err(format!("absmax {max} at [{index}], error {error} at [{i}] >= {bound}"));
    }
    if let Some(epsilon) = atol.filter(|&e| rtol.is_none() && max >= e) {
        return Err(format!("absmax {max} at [{index}] >= {epsilon}"));
    }
    Ok(())
}
