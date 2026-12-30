use crate::_src::deprecations;
use super::*;

fn floor_divide_int64(numerator: i64, denominator: i64) -> i64 {
    if denominator == 0 {
        // NumPy's integer floor-divide loop returns zero and records a
        // divide-by-zero floating status; the caller emits the shared
        // RuntimeWarning after the vectorized operation completes.
        return 0;
    }
    if numerator == i64::MIN && denominator == -1 {
        return i64::MIN;
    }
    let quotient = numerator / denominator;
    if ((numerator > 0) != (denominator > 0)) && quotient.wrapping_mul(denominator) != numerator {
        quotient - 1
    } else {
        quotient
    }
}

fn floor_float_to_bigint(value: f64) -> Result<BigInt, SourceError> {
    if value.is_nan() {
        return Err(assertion_error(""));
    }
    debug_assert!(value.is_finite());
    let value = value.floor();
    if value >= 0.0 {
        Ok(BigInt::from(value as u128))
    } else {
        Ok(BigInt::from(value as i128))
    }
}

/// Factor a value that reached the source helper as a NumPy floating scalar.
///
/// The Python helper keeps `prime` as an arbitrary-precision integer, while
/// the NumPy scalar supplies the comparison, remainder, and division
/// operations.  Keeping that split matters for non-finite values: `+inf`
/// passes the source assertion and enters the trial loop.  Its first scalar
/// remainder is invalid and follows NumPy's warning policy; with an error
/// policy this returns before the otherwise unbounded source loop continues.
fn float_prime_factors(mut value: f64) -> Result<Vec<BigInt>, SourceError> {
    if value.is_nan() || value <= 0.0 {
        return Err(assertion_error(""));
    }

    let mut factors = Vec::new();
    let mut prime = BigInt::from(2_u8);
    loop {
        // Python computes p*p as an integer, then NumPy performs the scalar
        // comparison.  Every finite path that reaches this adapter has a
        // representable p; the f64 conversion models that scalar comparison.
        let prime_float = prime.to_string().parse::<f64>().unwrap_or(f64::INFINITY);
        if prime_float * prime_float > value {
            break;
        }

        loop {
            let remainder = value % prime_float;
            if remainder.is_nan() {
                warn_with_source_cause(
                    "invalid value encountered in scalar remainder",
                    "RuntimeWarning",
                )?;
            }
            if remainder != 0.0 {
                break;
            }
            factors.push(prime.clone());
            value /= prime_float;
        }
        prime += 1_u8;
    }
    if value > 1.0 {
        factors.push(floor_float_to_bigint(value)?);
    }
    Ok(factors)
}

fn warn_with_source_cause(message: &str, category: &str) -> Result<(), SourceError> {
    deprecations::warn_with_category(message, category, 1_u8).map_err(|error| {
        SourceError::with_cause(
            SourceErrorClass::RuntimeWarning,
            error.message.clone(),
            error,
        )
    })
}

fn emit_floor_divide_warnings(
    divide_by_zero: bool,
    overflow: bool,
    invalid: bool,
) -> Result<(), SourceError> {
    if divide_by_zero {
        deprecations::warn_with_category(
            "divide by zero encountered in floor_divide",
            "RuntimeWarning",
            1_u8,
        )
        .map_err(|error| {
            SourceError::with_cause(
                SourceErrorClass::RuntimeWarning,
                error.message.clone(),
                error,
            )
        })?;
    }
    if overflow {
        deprecations::warn_with_category(
            "overflow encountered in floor_divide",
            "RuntimeWarning",
            1_u8,
        )
        .map_err(|error| {
            SourceError::with_cause(
                SourceErrorClass::RuntimeWarning,
                error.message.clone(),
                error,
            )
        })?;
    }
    if invalid {
        warn_with_source_cause(
            "invalid value encountered in floor_divide",
            "RuntimeWarning",
        )?;
    }
    Ok(())
}

fn one_dimensional_broadcast_error(left: usize, right: usize) -> SourceError {
    source_value_error(format!(
        "operands could not be broadcast together with shapes ({left},) ({right},)"
    ))
}

fn broadcast_length(left: usize, right: usize) -> Result<usize, SourceError> {
    if left == right {
        Ok(left)
    } else if left == 1 {
        Ok(right)
    } else if right == 1 {
        Ok(left)
    } else {
        Err(one_dimensional_broadcast_error(left, right))
    }
}

fn cpython_axis_tuple_hash(value: &[usize]) -> u64 {
    cpython_tuple_hash64(value.iter().map(|&axis| axis as u64))
}

enum CpythonTupleSlot {
    Empty,
    Occupied { hash: u64, value: Vec<usize> },
}

struct CpythonTupleSet {
    slots: Vec<CpythonTupleSlot>,
    used: usize,
    fill: usize,
}

impl CpythonTupleSet {
    fn new() -> Self {
        Self {
            slots: (0..8).map(|_| CpythonTupleSlot::Empty).collect(),
            used: 0,
            fill: 0,
        }
    }

    fn insert(&mut self, value: Vec<usize>) {
        let hash = cpython_axis_tuple_hash(&value);
        let mask = self.slots.len() - 1;
        let mut index = (hash as usize) & mask;
        let mut perturb = hash;
        loop {
            for _ in 0..9 {
                match &self.slots[index] {
                    CpythonTupleSlot::Empty => {
                        self.slots[index] = CpythonTupleSlot::Occupied { hash, value };
                        self.used += 1;
                        self.fill += 1;
                        if self.fill.saturating_mul(5) >= mask.saturating_mul(3) {
                            self.resize();
                        }
                        return;
                    }
                    CpythonTupleSlot::Occupied {
                        hash: existing_hash,
                        value: existing_value,
                    } if *existing_hash == hash && *existing_value == value => return,
                    CpythonTupleSlot::Occupied { .. } => {
                        index = (index + 1) & mask;
                    }
                }
            }
            perturb >>= 5;
            index = (index
                .wrapping_mul(5)
                .wrapping_add(1)
                .wrapping_add(perturb as usize))
                & mask;
        }
    }

    fn resize(&mut self) {
        let requested = self.used.saturating_mul(4);
        let mut size = 8_usize;
        while size <= requested {
            size = size.saturating_mul(2);
        }
        let old_slots = std::mem::replace(
            &mut self.slots,
            (0..size).map(|_| CpythonTupleSlot::Empty).collect(),
        );
        self.fill = 0;
        self.used = 0;
        for slot in old_slots {
            if let CpythonTupleSlot::Occupied { hash, value } = slot {
                self.insert_rehashed(hash, value);
            }
        }
    }

    fn insert_rehashed(&mut self, hash: u64, value: Vec<usize>) {
        let mask = self.slots.len() - 1;
        let mut index = (hash as usize) & mask;
        let mut perturb = hash;
        loop {
            for _ in 0..9 {
                if matches!(self.slots[index], CpythonTupleSlot::Empty) {
                    self.slots[index] = CpythonTupleSlot::Occupied { hash, value };
                    self.used += 1;
                    self.fill += 1;
                    return;
                }
                index = (index + 1) & mask;
            }
            perturb >>= 5;
            index = (index
                .wrapping_mul(5)
                .wrapping_add(1)
                .wrapping_add(perturb as usize))
                & mask;
        }
    }

    fn into_values(self) -> Vec<Vec<usize>> {
        self.slots
            .into_iter()
            .filter_map(|slot| match slot {
                CpythonTupleSlot::Empty => None,
                CpythonTupleSlot::Occupied { value, .. } => Some(value),
            })
            .collect()
    }
}

fn insert_axis_combinations(
    set: &mut CpythonTupleSet,
    source: &[usize],
    remaining: usize,
    start: usize,
    current: &mut Vec<usize>,
) {
    if remaining == 0 {
        set.insert(current.clone());
        return;
    }
    if source.len().saturating_sub(start) < remaining {
        return;
    }
    let last = source.len() - remaining;
    for position in start..=last {
        current.push(source[position]);
        insert_axis_combinations(set, source, remaining - 1, position + 1, current);
        current.pop();
    }
}

struct FeasibleEnumeratorState {
    factors: Vec<BigInt>,
    assignments_by_factor: Vec<Vec<Vec<usize>>>,
    next_indices: Vec<usize>,
    physical_rank: usize,
    exhausted: bool,
}

pub struct FeasibleLogicalAxisAssignments<'a> {
    physical_mesh_shape: &'a [usize],
    assignment: &'a Array2<i64>,
    logical_axis_size: BigInt,
    state: Option<FeasibleEnumeratorState>,
    failed: bool,
}

impl<'a> FeasibleLogicalAxisAssignments<'a> {
    fn initialize(&mut self) -> Result<FeasibleEnumeratorState, SourceError> {
        let logical_factors = _get_prime_factors(self.logical_axis_size.clone())?;
        let mut factor_groups = Vec::<(BigInt, usize, Vec<usize>)>::new();
        for factor in logical_factors {
            if let Some((_, multiplicity, _)) = factor_groups
                .iter_mut()
                .find(|(known_factor, _, _)| *known_factor == factor)
            {
                *multiplicity += 1;
            } else {
                factor_groups.push((factor, 1, Vec::new()));
            }
        }

        let physical_shape_is_uint64 = self
            .physical_mesh_shape
            .iter()
            .any(|&value| value > i64::MAX as usize);
        let row_products = self
            .assignment
            .axis_iter(Axis(0))
            .map(|row| {
                row.iter()
                    .copied()
                    .fold(1_i64, |product, value| product.wrapping_mul(value))
            })
            .collect::<Vec<_>>();
        let output_len = broadcast_length(self.physical_mesh_shape.len(), row_products.len())?;
        enum AvailableDimension {
            Integer(BigInt),
            Float(f64),
        }

        let mut available_values = Vec::with_capacity(output_len);
        let mut divide_by_zero = false;
        let mut overflow = false;
        let mut invalid = false;
        for index in 0..output_len {
            let physical_index = if self.physical_mesh_shape.len() == 1 {
                0
            } else {
                index
            };
            let product = row_products[if row_products.len() == 1 { 0 } else { index }];
            if physical_shape_is_uint64 {
                let physical_value = self.physical_mesh_shape[physical_index] as f64;
                let product_value = product as f64;
                if product == 0 {
                    if physical_value == 0.0 {
                        invalid = true;
                    } else {
                        divide_by_zero = true;
                    }
                }
                let quotient = physical_value / product_value;
                if quotient.is_finite() {
                    // A finite binary64 integer above 2**53 is even. The
                    // source scalar helper removes those powers of two
                    // before its trial prime exceeds 2**53; the remaining
                    // odd value is exactly representable, so exact BigInt
                    // factorization has the same factors as the scalar path.
                    available_values.push(AvailableDimension::Integer(floor_float_to_bigint(
                        quotient,
                    )?));
                } else {
                    available_values.push(AvailableDimension::Float(quotient));
                }
            } else {
                let physical_value = i64::try_from(self.physical_mesh_shape[physical_index])
                    .expect("signed dtype discovery checked above");
                divide_by_zero |= product == 0;
                overflow |= physical_value == i64::MIN && product == -1;
                available_values.push(AvailableDimension::Integer(BigInt::from(
                    floor_divide_int64(physical_value, product),
                )));
            }
        }

        emit_floor_divide_warnings(divide_by_zero, overflow, invalid)?;

        for (index, available) in available_values.into_iter().enumerate() {
            let factors_for_dimension = match available {
                AvailableDimension::Integer(value) => _get_prime_factors(value)?,
                AvailableDimension::Float(value) => float_prime_factors(value)?,
            };
            for factor in factors_for_dimension {
                if let Some((_, _, axes)) = factor_groups
                    .iter_mut()
                    .find(|(known_factor, _, _)| *known_factor == factor)
                {
                    axes.push(index);
                }
            }
        }

        let mut factors = Vec::with_capacity(factor_groups.len());
        let mut assignments_by_factor = Vec::with_capacity(factor_groups.len());
        for (factor, multiplicity, axes) in factor_groups {
            let mut set = CpythonTupleSet::new();
            insert_axis_combinations(&mut set, &axes, multiplicity, 0, &mut Vec::new());
            factors.push(factor);
            assignments_by_factor.push(set.into_values());
        }
        let exhausted = assignments_by_factor.iter().any(Vec::is_empty);
        let next_indices = vec![0; assignments_by_factor.len()];
        Ok(FeasibleEnumeratorState {
            factors,
            assignments_by_factor,
            next_indices,
            physical_rank: self.physical_mesh_shape.len(),
            exhausted,
        })
    }
}

impl Iterator for FeasibleLogicalAxisAssignments<'_> {
    type Item = Result<Array1<i64>, SourceError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.failed {
            return None;
        }
        if self.state.is_none() {
            match self.initialize() {
                Ok(state) => self.state = Some(state),
                Err(error) => {
                    self.failed = true;
                    return Some(Err(error));
                }
            }
        }

        let mut factor_error = None;
        let mut output = None;
        {
            let state = self.state.as_mut().expect("initialized above");
            if state.exhausted {
                return None;
            }
            let mut result = Array1::from_elem(state.physical_rank, 1_i64);
            for (factor_index, choices) in state.assignments_by_factor.iter().enumerate() {
                let factor = match i64::try_from(&state.factors[factor_index]) {
                    Ok(factor) => factor,
                    Err(_) => {
                        factor_error = Some(overflow_error(
                            "Python integer too large to convert to NumPy int64",
                        ));
                        break;
                    }
                };
                for &physical_axis in &choices[state.next_indices[factor_index]] {
                    result[physical_axis] = result[physical_axis].wrapping_mul(factor);
                }
            }
            if factor_error.is_none() {
                output = Some(result);
                if state.next_indices.is_empty() {
                    state.exhausted = true;
                } else {
                    let mut advanced = false;
                    for index in (0..state.next_indices.len()).rev() {
                        state.next_indices[index] += 1;
                        if state.next_indices[index] < state.assignments_by_factor[index].len() {
                            advanced = true;
                            break;
                        }
                        state.next_indices[index] = 0;
                    }
                    if !advanced {
                        state.exhausted = true;
                    }
                }
            }
        }
        if let Some(error) = factor_error {
            self.failed = true;
            Some(Err(error))
        } else {
            output.map(Ok)
        }
    }
}

pub fn _enumerate_feasible_logical_axis_assignments<'a, L>(
    physical_mesh_shape: &'a [usize],
    assignment: &'a Array2<i64>,
    logical_axis_size: L,
) -> FeasibleLogicalAxisAssignments<'a>
where
    L: Into<BigInt>,
{
    FeasibleLogicalAxisAssignments {
        physical_mesh_shape,
        assignment,
        logical_axis_size: logical_axis_size.into(),
        state: None,
        failed: false,
    }
}

#[cfg(test)]
mod feasible_enumerator_tests {
    use super::*;
    use crate::_src::deprecations;

    #[test]
    fn signed_floor_divide_matches_numpy_edges() {
        assert_eq!(floor_divide_int64(i64::MIN, -1), i64::MIN);
        assert_eq!(floor_divide_int64(3, -2), -2);
        assert_eq!(floor_divide_int64(-3, 2), -2);
        assert_eq!(floor_divide_int64(3, 2), 1);
    }

    #[test]
    fn combined_floor_divide_warnings_preserve_order_and_cause() {
        let _warning_state = deprecations::test_support::WarningStateGuard::new();
        deprecations::set_warning_filter(deprecations::WarningFilter::Always);
        emit_floor_divide_warnings(true, true, false).unwrap();
        // The warning queue is process-global, so unrelated tests may append
        // their own entries; keep only this call's messages while preserving
        // their order and count.
        let warnings: Vec<_> = deprecations::take_warnings()
            .into_iter()
            .filter(|warning| warning.message.contains("in floor_divide"))
            .collect();
        assert_eq!(warnings.len(), 2);
        assert_eq!(
            warnings[0].message,
            "divide by zero encountered in floor_divide"
        );
        assert_eq!(warnings[1].message, "overflow encountered in floor_divide");

        deprecations::set_warning_filter(deprecations::WarningFilter::Error);
        let error = emit_floor_divide_warnings(true, true, false).unwrap_err();
        assert_eq!(error.class, SourceErrorClass::RuntimeWarning);
        assert!(error.cause().is_some());
    }
}
