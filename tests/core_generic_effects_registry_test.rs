use jax::_src::core::{GenericEffect, Primitive};
use jax::_src::effects::{
    EffectTypeSet, ErrorEffect, ShapeDtype, control_flow_allowed_effects,
    custom_derivatives_allowed_effects, lowerable_effects, ordered_effects,
    partial_eval_kept_effects, remat_allowed_effects, shardable_ordered_effects,
};

fn assert_initial_registry_len(registry: &EffectTypeSet, expected: usize) {
    assert_eq!(registry.len(), expected);
}

#[test]
fn generic_effect_registry_is_initialized_before_effect_construction() {
    // These first accesses must happen before constructing any Primitive or
    // GenericEffect, so constructor-only registration regressions fail here.
    assert_initial_registry_len(&lowerable_effects, 2);
    assert_initial_registry_len(&control_flow_allowed_effects, 2);
    assert_initial_registry_len(&custom_derivatives_allowed_effects, 2);
    assert_initial_registry_len(&remat_allowed_effects, 1);
    assert_initial_registry_len(&ordered_effects, 0);
    assert_initial_registry_len(&shardable_ordered_effects, 0);
    assert_initial_registry_len(&partial_eval_kept_effects, 0);

    let generic = GenericEffect::new(Primitive::new("registry-probe"));
    assert!(lowerable_effects.contains(&generic));
    assert!(control_flow_allowed_effects.contains(&generic));
    assert!(custom_derivatives_allowed_effects.contains(&generic));
    assert!(!remat_allowed_effects.contains(&generic));
    assert!(!ordered_effects.contains(&generic));
    assert!(!shardable_ordered_effects.contains(&generic));
    assert!(!partial_eval_kept_effects.contains(&generic));

    let error = ErrorEffect::new("registry-error", std::iter::empty::<ShapeDtype>());
    assert!(lowerable_effects.contains(&error));
    assert!(control_flow_allowed_effects.contains(&error));
    assert!(custom_derivatives_allowed_effects.contains(&error));
    assert!(remat_allowed_effects.contains(&error));
    assert!(!ordered_effects.contains(&error));
    assert!(!shardable_ordered_effects.contains(&error));
    assert!(!partial_eval_kept_effects.contains(&error));
}
