use jax::_src::pallas::core::{BlockDim, BlockSpec, MemorySpace};
use jax::_src::pallas::cost_estimate::CostEstimate;
use jax::_src::pallas::pallas_call::PallasCallOptions;
use jax::_src::pallas::primitives::{load_p, program_id_p};
use jax::_src::pallas::triton::TritonCompilerParams;
use jax::_src::pallas::utils::{cdiv, next_power_of_2};

#[test]
fn src_pallas_helpers_work() {
    let bs = BlockSpec::new(
        vec![BlockDim::blocked(16), BlockDim::blocked(32)],
        Some(MemorySpace::Default),
    );
    assert_eq!(bs.memory_space(), MemorySpace::Default);

    let ce = CostEstimate::default();
    assert_eq!(ce.flops, 0);

    assert_eq!(cdiv(10, 3), 4);
    assert_eq!(cdiv(10, 0), 0);
    assert_eq!(next_power_of_2(0), 1);
    assert_eq!(next_power_of_2(5), 8);
    assert_eq!(next_power_of_2(8), 8);

    assert!(!PallasCallOptions::default().interpret);
    assert_eq!(program_id_p().name().unwrap(), "program_id");
    assert_eq!(load_p().name().unwrap(), "masked_load");
    assert_eq!(TritonCompilerParams::default().num_warps, 0);
}
