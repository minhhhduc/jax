use jax::_src::core::{
    AbstractValueRef, Atom, CoreIrValue, Jaxpr, JaxprConstructionRuntime, JaxprEqnContext,
    JaxprEqnContextProvider, JaxprParams, ShapedArray, SourceError, Var, new_jaxpr_eqn,
    primitive, primitive_ref,
};
use jax::_src::dtypes::DType;
use jax::_src::effects::Effects;
use jax::_src::core::Inline;
use jax::_src::pjit::{PjitFrontendOptions, PjitOptions, pjit_lower, validate_aval_shardings};
use jax::_src::sharding::Sharding;
use jax::_src::source_info_util::new_source_info;
use num_bigint::BigInt;

struct Ctx;

struct DivisibleSharding;

impl Sharding for DivisibleSharding {
    fn num_devices(&self) -> usize {
        2
    }

    fn memory_kind(&self) -> Option<&str> {
        None
    }

    fn shard_shape(
        &self,
        global_shape: &[usize],
    ) -> Result<Vec<usize>, jax::_src::core::CoreIrError> {
        if global_shape.first().is_some_and(|size| size % 2 != 0) {
            return Err(jax::_src::core::CoreIrError::ValueError {
                message: "leading dimension is not divisible by mesh axis".to_owned(),
            });
        }
        Ok(global_shape.iter().map(|size| size / 2).collect())
    }

    fn is_fully_replicated(&self) -> bool {
        false
    }

    fn is_fully_addressable(&self) -> bool {
        true
    }
}

impl JaxprEqnContextProvider for Ctx {
    fn current_xla_metadata(&self) -> Result<Option<Vec<(String, CoreIrValue)>>, SourceError> {
        Ok(None)
    }
    fn jaxpr_eqn_ctx_values(&self) -> Result<Vec<CoreIrValue>, SourceError> {
        Ok(Vec::new())
    }
}
impl JaxprConstructionRuntime for Ctx {
    fn enable_checks(&self) -> bool {
        false
    }
}

#[test]
fn pjit_lower_validates_options_and_emits_stablehlo() {
    let aval = AbstractValueRef::new(ShapedArray::new(vec![BigInt::from(3)], DType::Float32, false));
    let x = Var::new(aval.clone());
    let out = Var::new(aval);
    let eqn = new_jaxpr_eqn(
        vec![Atom::Var(x.clone())],
        vec![out.clone()],
        primitive_ref(&primitive("neg")),
        JaxprParams::default(),
        Effects::new(),
        Some(new_source_info()),
        JaxprEqnContext::new(&Ctx).unwrap(),
    );
    let jaxpr = Jaxpr::new_normal(
        &Ctx,
        vec![],
        vec![x],
        vec![Atom::Var(out)],
        vec![eqn],
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap();

    let ok_opts = PjitOptions {
        in_shardings_count: Some(1),
        out_shardings_count: Some(1),
        donate_argnums: vec![0],
    };
    let lowered = pjit_lower("pjit_neg", &jaxpr, &ok_opts).unwrap();
    assert!(lowered.as_text().contains("stablehlo.negate"));

    let bad_donate = PjitOptions {
        donate_argnums: vec![5],
        ..Default::default()
    };
    assert!(pjit_lower("pjit_neg", &jaxpr, &bad_donate).is_err());

    let bad_in = PjitOptions {
        in_shardings_count: Some(2),
        ..Default::default()
    };
    assert!(pjit_lower("pjit_neg", &jaxpr, &bad_in).is_err());
}

#[test]
fn pjit_aval_sharding_contracts_validate_shape_and_unspecified_entries() {
    let sharding = DivisibleSharding;
    assert!(
        validate_aval_shardings(
            &[Some(&sharding), None],
            &[&[4, 8], &[3]],
            &["x", "y"],
            "pjit arguments",
        )
        .is_ok()
    );
    let error =
        validate_aval_shardings(&[Some(&sharding)], &[&[3, 8]], &["arg0"], "pjit arguments")
            .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("pjit arguments with rusttree key path arg0")
    );
    assert!(validate_aval_shardings(&[None], &[&[4]], &[], "pjit outputs").is_err());
}

#[test]
fn pjit_frontend_contract_normalizes_arguments_and_placement() {
    let frontend = PjitFrontendOptions {
        static_argnums: vec![0],
        static_argnames: vec!["scale".to_owned()],
        donate_argnums: vec![1],
        donate_argnames: vec!["x".to_owned()],
        keep_unused: true,
        inline: Inline::JaxLate,
        ..Default::default()
    };
    frontend.validate(3, false, false).unwrap();
    assert_eq!(frontend.dynamic_donation_mask(3).unwrap(), [true, false]);
    assert!(frontend.keep_unused);
    assert_eq!(frontend.inline, Inline::JaxLate);

    let error = PjitFrontendOptions {
        static_argnums: vec![0],
        donate_argnums: vec![0],
        ..Default::default()
    }
    .validate(1, false, false)
    .unwrap_err();
    assert!(error.to_string().contains("cannot intersect"));

    let error = PjitFrontendOptions {
        backend: Some("cpu".to_owned()),
        ..Default::default()
    }
    .validate(1, true, false)
    .unwrap_err();
    assert!(error.to_string().contains("in_shardings should not be specified"));
}
