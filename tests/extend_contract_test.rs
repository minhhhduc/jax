use std::sync::Arc;

use indexmap::IndexMap;
use jax::_src::core::{CoreIrError, CoreIrValue};
use jax::extend::{self, ifrt_programs, linear_util, lowering, pallas, random, sharding};

#[test]
fn extend_module_exports_and_native_descriptors_are_present() {
    assert!(extend::has_extend_export("linear_util"));
    assert!(extend::has_extend_export("ifrt_programs"));
    assert_eq!(ifrt_programs::ifrt_programs, ifrt_programs::IFRT_PROGRAMS);
    assert!(pallas::has_pallas_export("GridMapping"));
    assert!(lowering::upstream_dialects.contains("stablehlo"));
    assert_eq!(lowering::upstream_dialects.names().len(), 12);
    let _: lowering::JaxIrContext = Default::default();
    let _: lowering::LoweringRuleContext = Default::default();
}

#[test]
fn extend_linear_util_wrap_init_uses_optional_debug_info() {
    let callable: linear_util::WrappedCallable = Arc::new(|args, _kwargs| Ok(Arc::clone(&args[0])));
    let wrapped = linear_util::wrap_init(callable, None, None);
    assert_eq!(wrapped.debug_info().func_name(), "<missing_debug_info>");
    let value = wrapped
        .call_wrapped(&[Arc::new(7_i32) as CoreIrValue], &IndexMap::new())
        .unwrap();
    assert_eq!(*value.downcast::<i32>().unwrap(), 7);
    let _cache = linear_util::cache();
}

#[test]
fn extend_random_contract_keeps_prng_descriptors_and_callbacks() {
    let spec = random::define_prng_impl(
        vec![2],
        |value: &CoreIrValue| Ok(value.clone()),
        |value: &CoreIrValue, _shape: &[usize]| Ok(value.clone()),
        |value: &CoreIrValue, _width: u32, _shape: &[usize]| Ok(value.clone()),
        |value: &CoreIrValue, _data: u32| Ok(value.clone()),
        "custom",
        "custom",
    );
    let value: CoreIrValue = Arc::new(9_u32);
    assert_eq!(
        *random::random_seed(&value, &spec)
            .unwrap()
            .downcast::<u32>()
            .unwrap(),
        9
    );
    assert_eq!(random::threefry2x32_p.name, "threefry2x32");
    assert_eq!(
        random::threefry_2x32([0, 0], [0, 0]),
        [0x6b200159, 0x99ba4efe]
    );
    assert_eq!(random::threefry_prng_impl().tag(), "fry");
    assert_eq!(random::rbg_prng_impl().key_shape(), &[4]);
}

#[test]
fn extend_sharding_contract_preserves_opaque_proto_and_gspmd_metadata() {
    let op = sharding::get_op_sharding_from_serialized_proto(&[1, 2, 3]).unwrap();
    assert_eq!(op.serialized(), &[1, 2, 3]);
    let hlo = sharding::HloSharding::replicated(2);
    let gspmd = sharding::GSPMDSharding::new(vec![0, 1], hlo.clone(), Some("device".to_owned()));
    assert_eq!(gspmd.devices(), &[0, 1]);
    assert_eq!(gspmd.memory_kind(), Some("device"));
    assert!(gspmd.is_fully_replicated());
    assert!(matches!(
        sharding::get_hlo_sharding_from_serialized_proto(&[1]),
        Err(CoreIrError::UnsupportedProvider { .. })
    ));
    assert!(matches!(
        sharding::get_serialized_proto_from_hlo_sharding(&hlo),
        Err(CoreIrError::UnsupportedProvider { .. })
    ));
}
