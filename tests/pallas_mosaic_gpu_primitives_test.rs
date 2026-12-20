//! Port checks for the Mosaic GPU primitive argument validation.

use jax::_src::core::{CoreIrError, SourceError};
use jax::_src::layout::LayoutMode;
use jax::_src::pallas::core::MemorySpace as PallasMemorySpace;
use jax::_src::pallas::mosaic_gpu::core::MemorySpace;
use jax::_src::pallas::mosaic_gpu::primitives::{
    check_barrier_ref, check_is_ref, check_layout_mode, check_ref, check_ref_from_pallas,
    wait_gmem_to_smem_checks,
};

fn source_error(error: CoreIrError) -> SourceError {
    match error {
        CoreIrError::Source(error) => error,
        other => panic!("expected a source error, got {other:?}"),
    }
}

#[test]
fn ref_memory_space_checks() {
    assert!(check_ref(None, MemorySpace::Gmem, "copy", "Ref{gmem}").is_ok());
    assert!(check_ref(Some(MemorySpace::Smem), MemorySpace::Smem, "copy", "Ref").is_ok());
    assert!(source_error(
        check_ref(Some(MemorySpace::Gmem), MemorySpace::Smem, "copy", "Ref{gmem}").unwrap_err()
    )
    .message()
    .contains("copy must be a SMEM reference, got Ref{gmem}"));
    assert!(source_error(
        check_ref(Some(MemorySpace::Regs), MemorySpace::Tmem, "tmem", "Ref{regs}").unwrap_err()
    )
    .message()
    .contains("must be a TMEM reference"));

    assert!(check_barrier_ref(Some(MemorySpace::Smem), "Barrier").is_ok());
    assert!(source_error(check_barrier_ref(None, "Barrier").unwrap_err())
        .message()
        .contains("barrier must be a SMEM reference"));

    assert!(source_error(check_is_ref(false, "copy", "4").unwrap_err())
        .message()
        .contains("copy must be a reference, got 4"));
    assert!(check_is_ref(true, "copy", "Ref").is_ok());

    // Default/None pallas spaces are treated as GMEM.
    assert!(check_ref_from_pallas(None, MemorySpace::Gmem, "copy", "Ref").is_ok());
    assert!(check_ref_from_pallas(
        Some(PallasMemorySpace::Default),
        MemorySpace::Gmem,
        "copy",
        "Ref"
    )
    .is_ok());
    assert!(check_ref_from_pallas(Some(PallasMemorySpace::Any), MemorySpace::Gmem, "copy", "Ref")
        .is_err());
}

#[test]
fn layout_mode_and_wait_checks() {
    assert!(check_layout_mode(LayoutMode::Auto).is_ok());
    assert!(check_layout_mode(LayoutMode::PallasGpu).is_ok());
    assert!(source_error(check_layout_mode(LayoutMode::Jax).unwrap_err())
        .message()
        .contains("Layout mode must be PALLAS_GPU or AUTO, when tracing a Pallas/Mosaic GPU kernel, but got LayoutMode.JAX"));
    assert!(source_error(check_layout_mode(LayoutMode::PallasTpu).unwrap_err())
        .message()
        .contains("LayoutMode.PALLAS_TPU"));

    assert!(wait_gmem_to_smem_checks(0).is_ok());
    assert!(wait_gmem_to_smem_checks(7).is_ok());
    assert!(source_error(wait_gmem_to_smem_checks(-1).unwrap_err())
        .message()
        .contains("n must be a non-negative integer, got -1"));
}
