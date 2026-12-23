//! Full source translation of `jax/_src/pallas/mosaic/helpers.py`.

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

fn value_error(msg: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, msg))
}

/// Joins sub-byte bit segments (`two_bits`, `four_bits`) into an 8-bit container (`i8`).
///
/// When both are provided, `four_bits` occupies bits `[3:0]` and `two_bits` occupies
/// bits `[5:4]`, with upper bits `[7:6]` zero-filled.
pub fn join_bits(
    two_bits: Option<(&[usize], &[u8])>,
    four_bits: Option<(&[usize], &[u8])>,
) -> Result<(Vec<usize>, Vec<i8>), CoreIrError> {
    match (two_bits, four_bits) {
        (None, None) => Err(value_error("At least one bit segment must be specified.")),
        (Some((shape2, vals2)), None) => {
            let out = vals2.iter().map(|&v| (v & 0b11) as i8).collect();
            Ok((shape2.to_vec(), out))
        }
        (None, Some((shape4, vals4))) => {
            let out = vals4.iter().map(|&v| (v & 0b1111) as i8).collect();
            Ok((shape4.to_vec(), out))
        }
        (Some((shape2, vals2)), Some((shape4, vals4))) => {
            if shape2 != shape4 {
                return Err(value_error(format!(
                    "Shapes of two_bits {shape2:?} and four_bits {shape4:?} must match."
                )));
            }
            if vals2.len() != vals4.len() {
                return Err(value_error("Mismatched element counts for two_bits and four_bits."));
            }
            let out = vals2
                .iter()
                .zip(vals4.iter())
                .map(|(&hi, &lo)| (((hi & 0b11) << 4) | (lo & 0b1111)) as i8)
                .collect();
            Ok((shape4.to_vec(), out))
        }
    }
}

/// Splits an 8-bit array into sub-byte bit segments ordered LSB → MSB.
/// Supported bitwidths are `2` and `4`, with total sum `<= 8`.
pub fn split_bits(x: &[i8], bitwidths: &[usize]) -> Result<Vec<Vec<u8>>, CoreIrError> {
    let total: usize = bitwidths.iter().sum();
    if total > 8 {
        return Err(value_error(format!(
            "Total bitwidth {total} exceeds 8 bits."
        )));
    }
    let mut results = Vec::with_capacity(bitwidths.len());
    let mut shift = 0usize;
    for &bw in bitwidths {
        if bw != 2 && bw != 4 {
            return Err(value_error(format!(
                "Unsupported bitwidth: {bw}. Only 2 and 4 are supported."
            )));
        }
        let mask = (1u8 << bw) - 1;
        let seg = x
            .iter()
            .map(|&v| ((v as u8) >> shift) & mask)
            .collect();
        results.push(seg);
        shift += bw;
    }
    Ok(results)
}

/// Unpacks 2-bit and 4-bit split layout arrays into a 6b-in-8b container (`i8`).
pub fn unpack_fp6(
    two_bits: (&[usize], &[u8]),
    four_bits: (&[usize], &[u8]),
) -> Result<(Vec<usize>, Vec<i8>), CoreIrError> {
    join_bits(Some(two_bits), Some(four_bits))
}

/// Packs a 6b-in-8b container array into `(two_bits, four_bits)`.
pub fn pack_fp6(fp6_in_8b: &[i8]) -> Result<(Vec<u8>, Vec<u8>), CoreIrError> {
    let mut parts = split_bits(fp6_in_8b, &[4, 2])?;
    let two_bits = parts.pop().unwrap();
    let four_bits = parts.pop().unwrap();
    Ok((two_bits, four_bits))
}

/// Executes `f` only when `core_id == 0` (or unconditionally when `num_cores == 1`).
pub fn run_on_first_core<R>(num_cores: usize, core_id: usize, f: impl FnOnce() -> R) -> Option<R> {
    if num_cores == 1 || core_id == 0 {
        Some(f())
    } else {
        None
    }
}

/// Source `sync_copy`: a synchronous DMA copy over a RustTree of refs.
///
/// Provider boundary: needs `run_scoped` and the async-copy descriptors.
pub fn sync_copy(_add: bool) -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::NotImplementedError,
        "plm.sync_copy needs run_scoped and the async-copy primitives",
    ))
}

/// Source `core_barrier`: synchronize all cores in an axis.
///
/// Provider boundary: needs `semaphore_signal`/`semaphore_wait`.
pub fn core_barrier() -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::NotImplementedError,
        "plm.core_barrier needs the semaphore_signal/semaphore_wait primitives",
    ))
}
