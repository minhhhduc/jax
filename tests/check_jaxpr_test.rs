use std::sync::Arc;

use indexmap::IndexMap;

use jax::_src::core::{
    AbstractValueRef, Atom, CoreIrValue, Jaxpr, JaxprConstructionRuntime, JaxprEqnContext,
    JaxprEqnContextProvider, JaxprParams, JaxprTuple, Literal, Primitive, PrimitiveRef,
    ShapedArray, SourceError, SourceErrorClass, Var, check_eqn, check_jaxpr, new_jaxpr_eqn,
    typecompat, typematch,
};
use jax::_src::dtypes::DType;
use jax::_src::effects::{
    Effect, EffectValue, Effects, ErrorEffect, JaxprInputEffectClass,
};
use jax::_src::source_info_util::new_source_info;

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct Boom;

impl std::fmt::Display for Boom {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("Boom")
    }
}

#[derive(Debug)]
struct VarInputEffect {
    var: Var,
}

impl Effect for VarInputEffect {
    fn jaxpr_input_effect_var(&self) -> Option<&dyn JaxprInputEffectClass<Input = Var>> {
        Some(self)
    }
}

impl JaxprInputEffectClass for VarInputEffect {
    type Input = Var;

    fn source_class_id(&self) -> std::any::TypeId {
        std::any::TypeId::of::<Self>()
    }

    fn input(&self) -> &Self::Input {
        &self.var
    }

    fn replace_input(&self, input: Self::Input) -> Self {
        Self { var: input }
    }
}

struct EmptyCtxProvider;

impl JaxprEqnContextProvider for EmptyCtxProvider {
    fn current_xla_metadata(&self) -> Result<Option<Vec<(String, CoreIrValue)>>, SourceError> {
        Ok(None)
    }

    fn jaxpr_eqn_ctx_values(&self) -> Result<Vec<CoreIrValue>, SourceError> {
        Ok(Vec::new())
    }
}

impl JaxprConstructionRuntime for EmptyCtxProvider {
    fn enable_checks(&self) -> bool {
        true
    }
}

fn scalar_aval(dtype: DType, weak: bool) -> AbstractValueRef {
    AbstractValueRef::new(ShapedArray::new(Vec::new(), dtype, weak))
}

fn ctx() -> JaxprEqnContext {
    JaxprEqnContext::new(&EmptyCtxProvider).unwrap()
}

/// A primitive whose abstract eval returns the first input's type.
fn identity_primitive() -> Primitive {
    let primitive = Primitive::new("check_identity");
    primitive.def_impl(Arc::new(|args, _| Ok(Arc::clone(&args[0]))));
    primitive.def_abstract_eval(Arc::new(|args, _| Ok(Arc::clone(&args[0]))));
    primitive
}

#[test]
fn typematch_ignores_weak_type_and_no_dtype_check_ignores_dtype() {
    let weak = scalar_aval(DType::Float32, true);
    let strong = scalar_aval(DType::Float32, false);
    assert!(typematch(&weak, &strong, false));
    assert!(typecompat(&weak, &strong));

    let other = scalar_aval(DType::Float64, false);
    assert!(!typematch(&weak, &other, false));
    assert!(typematch(&weak, &other, true));
}

#[test]
fn valid_jaxpr_passes() {
    let primitive = identity_primitive();
    let x = Var::new(scalar_aval(DType::Float32, false));
    let y = Var::new(scalar_aval(DType::Float32, false));
    let jaxpr = Jaxpr::new_normal(
        &EmptyCtxProvider,
        Vec::new(),
        vec![x.clone()],
        vec![Atom::Var(y.clone())],
        vec![new_jaxpr_eqn(
            vec![Atom::Var(x)],
            vec![y],
            PrimitiveRef::from(&primitive),
            IndexMap::new(),
            Effects::new(),
            Some(new_source_info()),
            ctx(),
        )],
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap();
    check_jaxpr(&jaxpr).unwrap();
}

#[test]
fn undefined_and_duplicate_variables_are_rejected() {
    let primitive = identity_primitive();
    let x = Var::new(scalar_aval(DType::Float32, false));
    let free = Var::new(scalar_aval(DType::Float32, false));
    let y = Var::new(scalar_aval(DType::Float32, false));
    // `free` is used but never bound.
    let jaxpr = Jaxpr::new_normal(
        &EmptyCtxProvider,
        Vec::new(),
        vec![x],
        vec![Atom::Var(y.clone())],
        vec![new_jaxpr_eqn(
            vec![Atom::Var(free)],
            vec![y],
            PrimitiveRef::from(&primitive),
            IndexMap::new(),
            Effects::new(),
            Some(new_source_info()),
            ctx(),
        )],
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap();
    let error = check_jaxpr(&jaxpr).unwrap_err();
    assert_eq!(error.class(), SourceErrorClass::JaxprTypeError);
    assert!(
        error.message().contains("not defined"),
        "{}",
        error.message()
    );
    assert!(error.message().contains("while checking jaxpr:"));

    // Binding the same variable twice is rejected.
    let duplicate = Var::new(scalar_aval(DType::Float32, false));
    let out = Var::new(scalar_aval(DType::Float32, false));
    let jaxpr = Jaxpr::new_normal(
        &EmptyCtxProvider,
        Vec::new(),
        vec![duplicate.clone(), duplicate.clone()],
        vec![Atom::Var(out)],
        Vec::new(),
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap();
    let error = check_jaxpr(&jaxpr).unwrap_err();
    assert!(
        error.message().contains("already bound"),
        "{}",
        error.message()
    );
}

#[test]
fn inconsistent_binder_types_are_rejected() {
    let primitive = identity_primitive();
    let x = Var::new(scalar_aval(DType::Float32, false));
    // The binder claims int32 while abstract eval infers f32.
    let y = Var::new(scalar_aval(DType::Int32, false));
    let jaxpr = Jaxpr::new_normal(
        &EmptyCtxProvider,
        Vec::new(),
        vec![x.clone()],
        vec![Atom::Var(y.clone())],
        vec![new_jaxpr_eqn(
            vec![Atom::Var(x)],
            vec![y],
            PrimitiveRef::from(&primitive),
            IndexMap::new(),
            Effects::new(),
            Some(new_source_info()),
            ctx(),
        )],
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap();
    let error = check_jaxpr(&jaxpr).unwrap_err();
    assert!(
        error.message().contains("inconsistently typed as"),
        "{}",
        error.message()
    );
    assert!(error.message().contains("in equation:"));
}

#[test]
fn effect_mismatches_are_rejected() {
    let boom = || ErrorEffect::new(Boom, Vec::<jax::_src::effects::ShapeDtype>::new());
    let plain = Primitive::new("check_plain");
    plain.def_impl(Arc::new(|args, _| Ok(Arc::clone(&args[0]))));
    plain.def_abstract_eval(Arc::new(|args, _| Ok(Arc::clone(&args[0]))));

    let x = Var::new(scalar_aval(DType::Float32, false));
    let y = Var::new(scalar_aval(DType::Float32, false));
    let mut annotated = Effects::new();
    annotated.insert(boom());
    let jaxpr = Jaxpr::new_normal(
        &EmptyCtxProvider,
        Vec::new(),
        vec![x.clone()],
        vec![Atom::Var(y.clone())],
        vec![new_jaxpr_eqn(
            vec![Atom::Var(x.clone())],
            vec![y.clone()],
            PrimitiveRef::from(&plain),
            IndexMap::new(),
            annotated,
            Some(new_source_info()),
            ctx(),
        )],
        {
            let mut effects = Effects::new();
            effects.insert(boom());
            effects
        },
        None,
        false,
        None,
    )
    .unwrap();
    let error = check_jaxpr(&jaxpr).unwrap_err();
    assert!(
        error
            .message()
            .contains("Inferred effects do not match equation effects"),
        "{}",
        error.message()
    );

    // An equation effect that the jaxpr does not declare is rejected.
    let effectful = Primitive::new("check_effectful");
    effectful.def_impl(Arc::new(|args, _| Ok(Arc::clone(&args[0]))));
    effectful.def_effectful_abstract_eval(Arc::new(|args, _| {
        let mut effects = Effects::new();
        effects.insert(ErrorEffect::new(
            Boom,
            Vec::<jax::_src::effects::ShapeDtype>::new(),
        ));
        Ok(Arc::new(JaxprTuple::new(vec![
            Arc::clone(&args[0]),
            Arc::new(effects) as CoreIrValue,
        ])) as CoreIrValue)
    }));
    let x = Var::new(scalar_aval(DType::Float32, false));
    let y = Var::new(scalar_aval(DType::Float32, false));
    let mut annotated = Effects::new();
    annotated.insert(boom());
    let jaxpr = Jaxpr::new_normal(
        &EmptyCtxProvider,
        Vec::new(),
        vec![x.clone()],
        vec![Atom::Var(y.clone())],
        vec![new_jaxpr_eqn(
            vec![Atom::Var(x)],
            vec![y],
            PrimitiveRef::from(&effectful),
            IndexMap::new(),
            annotated,
            Some(new_source_info()),
            ctx(),
        )],
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap();
    let error = check_jaxpr(&jaxpr).unwrap_err();
    assert!(
        error
            .message()
            .contains("Equation effect not present in jaxpr effects"),
        "{}",
        error.message()
    );
}

#[test]
fn jaxpr_input_effects_must_reference_a_lambda_input() {
    let x = Var::new(scalar_aval(DType::Float32, false));
    let y = Var::new(scalar_aval(DType::Float32, false));
    let foreign = Var::new(scalar_aval(DType::Float32, false));
    let effect = EffectValue::new(VarInputEffect { var: foreign });
    let primitive = Primitive::new("check_input_effect");
    let inferred_effect = effect.clone();
    primitive.def_effectful_abstract_eval(Arc::new(move |args, _| {
        let mut effects = Effects::new();
        effects.insert(inferred_effect.clone());
        Ok(Arc::new(JaxprTuple::new(vec![
            args[0].clone(),
            Arc::new(effects) as CoreIrValue,
        ])) as CoreIrValue)
    }));
    let mut equation_effects = Effects::new();
    equation_effects.insert(effect.clone());
    let mut jaxpr_effects = Effects::new();
    jaxpr_effects.insert(effect);
    let jaxpr = Jaxpr::new_normal(
        &EmptyCtxProvider,
        Vec::new(),
        vec![x.clone()],
        vec![Atom::Var(y.clone())],
        vec![new_jaxpr_eqn(
            vec![Atom::Var(x)],
            vec![y],
            PrimitiveRef::from(&primitive),
            IndexMap::new(),
            equation_effects,
            Some(new_source_info()),
            ctx(),
        )],
        jaxpr_effects,
        None,
        false,
        None,
    )
    .unwrap();

    let error = check_jaxpr(&jaxpr).unwrap_err();
    assert_eq!(error.class(), SourceErrorClass::JaxprTypeError);
    assert!(error
        .message()
        .contains("Invalid `JaxprInputEffect`: must correspond to a jaxpr invar"),
        "{}",
        error.message());
}

#[test]
fn provider_owned_primitives_report_the_boundary() {
    struct ProviderAdd;
    impl jax::_src::core::PrimitiveProvider for ProviderAdd {
        fn name(&self) -> Result<String, SourceError> {
            Ok("prov_add".to_owned())
        }
    }
    let error = check_eqn(
        &PrimitiveRef::new(ProviderAdd),
        &[],
        &JaxprParams::default(),
    )
    .unwrap_err();
    assert_eq!(error.class(), SourceErrorClass::JaxprTypeError);
    assert!(
        error.message().contains("provider-owned"),
        "{}",
        error.message()
    );
}

#[test]
fn literal_values_must_match_their_annotation() {
    let primitive = identity_primitive();
    let x = Var::new(scalar_aval(DType::Float32, false));
    // A host int literal does not match an f32 annotation.
    let bad = Literal::new(
        Arc::new(1_i64) as CoreIrValue,
        scalar_aval(DType::Float32, false),
    );
    let y = Var::new(scalar_aval(DType::Float32, false));
    let jaxpr = Jaxpr::new_normal(
        &EmptyCtxProvider,
        Vec::new(),
        vec![x.clone()],
        vec![Atom::Var(y.clone())],
        vec![new_jaxpr_eqn(
            vec![Atom::Var(x), Atom::Literal(bad)],
            vec![y],
            PrimitiveRef::from(&primitive),
            IndexMap::new(),
            Effects::new(),
            Some(new_source_info()),
            ctx(),
        )],
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap();
    let error = check_jaxpr(&jaxpr).unwrap_err();
    assert!(
        error
            .message()
            .contains("does not match its type annotation"),
        "{}",
        error.message()
    );
}

#[test]
fn nested_param_jaxprs_are_checked() {
    let call = Primitive::new("check_call");
    call.def_impl(Arc::new(|args, _| Ok(Arc::clone(&args[0]))));
    call.def_abstract_eval(Arc::new(|args, _| Ok(Arc::clone(&args[0]))));
    // A subjaxpr with a free variable is invalid and must surface from check_eqn.
    let free = Var::new(scalar_aval(DType::Float32, false));
    let sub_out = Var::new(scalar_aval(DType::Float32, false));
    let sub = Jaxpr::new_normal(
        &EmptyCtxProvider,
        Vec::new(),
        Vec::new(),
        vec![Atom::Var(sub_out)],
        vec![new_jaxpr_eqn(
            vec![Atom::Var(free)],
            vec![Var::new(scalar_aval(DType::Float32, false))],
            PrimitiveRef::from(&identity_primitive()),
            IndexMap::new(),
            Effects::new(),
            Some(new_source_info()),
            ctx(),
        )],
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap();
    let mut params = IndexMap::new();
    params.insert("call_jaxpr".to_owned(), Arc::new(sub) as CoreIrValue);
    let x = Var::new(scalar_aval(DType::Float32, false));
    let error = check_eqn(
        &PrimitiveRef::from(&call),
        &[x.aval()],
        &Arc::new(std::sync::RwLock::new(params)),
    )
    .unwrap_err();
    assert!(
        error.message().contains("not defined"),
        "{}",
        error.message()
    );
}
