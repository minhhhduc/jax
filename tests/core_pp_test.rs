use std::any::TypeId;
use std::sync::Arc;

use indexmap::IndexMap;
use jax::_src::core::{
    AbstractValue, AbstractValueRef, Atom, Jaxpr, JaxprConstructionRuntime, JaxprEqnContext,
    JaxprEqnContextProvider, JaxprPpContext, JaxprPpSettings, Literal, Primitive, PrimitiveRef,
    SourceError, Var, VarNameContext, dropvars, encode_digits_alphabetic, new_jaxpr_eqn, pp_eqn,
    pp_jaxpr, pp_jaxpr_eqn_range, pp_toplevel_jaxpr, pp_var, pp_vars,
};
use jax::_src::effects::{Effects, ErrorEffect};
use jax::_src::source_info_util::new_source_info;

#[derive(Clone, Debug, PartialEq)]
struct TensorAval {
    shape: Vec<usize>,
}

impl AbstractValue for TensorAval {
    fn concrete_type_id(&self) -> Option<TypeId> {
        Some(TypeId::of::<TensorAval>())
    }

    fn source_repr(&self) -> Result<String, SourceError> {
        let dims: Vec<String> = self.shape.iter().map(ToString::to_string).collect();
        Ok(format!("f64[{}]", dims.join(",")))
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct Boom;

impl std::fmt::Display for Boom {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("Boom")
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

use jax::_src::core::CoreIrValue;

fn scalar_aval() -> AbstractValueRef {
    AbstractValueRef::new(TensorAval { shape: Vec::new() })
}

fn vector_aval() -> AbstractValueRef {
    AbstractValueRef::new(TensorAval { shape: vec![2] })
}

fn ctx() -> JaxprEqnContext {
    JaxprEqnContext::new(&EmptyCtxProvider).unwrap()
}

/// Build `lambda x; let y = add(x, 1.0); in (y,)`.
fn simple_jaxpr() -> Jaxpr {
    let add = Primitive::new("add");
    let x = Var::new(scalar_aval());
    let y = Var::new(scalar_aval());
    let literal = Literal::new(Arc::new(1.0_f64) as CoreIrValue, scalar_aval());
    Jaxpr::new_normal(
        &EmptyCtxProvider,
        Vec::new(),
        vec![x.clone()],
        vec![Atom::Var(y.clone())],
        vec![new_jaxpr_eqn(
            vec![Atom::Var(x), Atom::Literal(literal)],
            vec![y],
            PrimitiveRef::from(&add),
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
    .unwrap()
}

#[test]
fn alphabetic_names_follow_the_source_encoding() {
    assert_eq!(encode_digits_alphabetic(0), "a");
    assert_eq!(encode_digits_alphabetic(25), "z");
    assert_eq!(encode_digits_alphabetic(26), "ba");
    assert_eq!(encode_digits_alphabetic(51), "bz");
    assert_eq!(encode_digits_alphabetic(-1), "*");
}

#[test]
fn context_assigns_stable_fresh_names() {
    let context = JaxprPpContext::new(None);
    let first = Var::new(scalar_aval());
    let second = Var::new(scalar_aval());
    assert_eq!(context.var_name(&first).unwrap(), "a");
    assert_eq!(context.var_name(&first).unwrap(), "a");
    assert_eq!(context.var_name(&second).unwrap(), "b");

    // Aliasing copies the printed name of the like-variable.
    let alias = Var::new(scalar_aval());
    context
        .suggest_same_var_names(&[Atom::Var(alias.clone())], &[Atom::Var(first.clone())])
        .unwrap();
    assert_eq!(context.var_name(&alias).unwrap(), "a");
}

#[test]
fn dropvars_maps_never_used_binders_to_underscore() {
    let jaxpr = simple_jaxpr();
    let names = dropvars(&jaxpr);
    // `y` is an output, so it keeps a real name; nothing is dropped here.
    assert!(names.is_empty());

    let add = Primitive::new("add");
    let x = Var::new(scalar_aval());
    let unused = Var::new(scalar_aval());
    let y = Var::new(scalar_aval());
    let jaxpr = Jaxpr::new_normal(
        &EmptyCtxProvider,
        Vec::new(),
        vec![x.clone()],
        vec![Atom::Var(y.clone())],
        vec![new_jaxpr_eqn(
            vec![Atom::Var(x)],
            vec![unused.clone()],
            PrimitiveRef::from(&add),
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
    let names = dropvars(&jaxpr);
    assert_eq!(
        names.get(&unused.allocation_id()).map(String::as_str),
        Some("_")
    );
}

#[test]
fn literal_printing_uses_the_value_and_optional_dtype() {
    let scalar = Literal::new(Arc::new(3_i64) as CoreIrValue, scalar_aval());
    let context = JaxprPpContext::new(None);
    assert_eq!(scalar.pretty_print(&context, false).unwrap(), "3");
    assert_eq!(scalar.pretty_print(&context, true).unwrap(), "3:f64[]");

    let flag = Literal::new(Arc::new(true) as CoreIrValue, scalar_aval());
    assert_eq!(flag.pretty_print(&context, false).unwrap(), "True");

    let array = Literal::new(Arc::new(vec![1.0_f64, 2.0]) as CoreIrValue, vector_aval());
    assert_eq!(array.pretty_print(&context, false).unwrap(), "[...]");
}

#[test]
fn pp_vars_renders_shapes_and_binder_links() {
    let context = JaxprPpContext::new(None);
    let x = Var::new(vector_aval());
    let doc = pp_vars(&[Atom::Var(x.clone())], &context, "", true, true).unwrap();
    assert_eq!(doc.to_string(), "a:f64[2]");
    let doc = pp_vars(&[Atom::Var(x.clone())], &context, "", false, false).unwrap();
    assert_eq!(doc.to_string(), "a");
    // Binder form carries an anchor; the reference form carries an href.
    assert!(
        pp_var(&Atom::Var(x), &context, false, true)
            .unwrap()
            .repr()
            .contains("anchor=\"v_a\"")
    );
}

#[test]
fn pp_jaxpr_renders_the_skeleton() {
    let jaxpr = simple_jaxpr();
    let context = JaxprPpContext::new(None);
    let settings = JaxprPpSettings::default();
    let rendered = pp_jaxpr(&jaxpr, &context, &settings).unwrap().to_string();
    assert_eq!(
        rendered,
        "{ lambda ; a:f64[]. let b:f64[] = add a 1.0:f64[] in (b,) }"
    );
}

#[test]
fn pp_jaxpr_respects_print_shapes_and_effects() {
    let jaxpr = simple_jaxpr();
    let context = JaxprPpContext::new(None);
    let settings = JaxprPpSettings::default().with_print_shapes(false);
    let rendered = pp_jaxpr(&jaxpr, &context, &settings).unwrap().to_string();
    assert_eq!(rendered, "{ lambda ; a. let b = add a 1.0:f64[] in (b,) }");

    let mut effects = Effects::new();
    effects.insert(ErrorEffect::new(
        Boom,
        Vec::<jax::_src::effects::ShapeDtype>::new(),
    ));
    let add = Primitive::new("add");
    let x = Var::new(scalar_aval());
    let y = Var::new(scalar_aval());
    let jaxpr = Jaxpr::new_normal(
        &EmptyCtxProvider,
        Vec::new(),
        vec![x.clone()],
        vec![Atom::Var(y.clone())],
        vec![new_jaxpr_eqn(
            vec![Atom::Var(x)],
            vec![y],
            PrimitiveRef::from(&add),
            IndexMap::new(),
            Effects::new(),
            Some(new_source_info()),
            ctx(),
        )],
        effects,
        None,
        false,
        None,
    )
    .unwrap();
    let settings = JaxprPpSettings::default().with_print_effects(true);
    let rendered = pp_jaxpr(&jaxpr, &JaxprPpContext::new(None), &settings)
        .unwrap()
        .to_string();
    assert!(rendered.ends_with("} }"), "{rendered}");
    assert!(rendered.contains(": { ErrorEffect"), "{rendered}");
}

#[test]
fn pp_eqn_range_marks_elided_regions() {
    let jaxpr = simple_jaxpr();
    let context = JaxprPpContext::new(None);
    let settings = JaxprPpSettings::default();
    let eqns = jaxpr.eqns().read().unwrap().clone();
    let whole = pp_eqn(&eqns[0], &context, &settings).unwrap().to_string();
    // `_pp_eqn` names the outvars before the invars.
    assert_eq!(whole, "a:f64[] = add b 1.0:f64[]");

    let head = pp_jaxpr_eqn_range(&jaxpr, 0, 0, &context, &settings)
        .unwrap()
        .to_string();
    assert!(head.contains("..."), "{head}");
}

#[test]
fn pp_toplevel_jaxpr_hoists_shared_subjaxprs() {
    let call = Primitive::new("call");
    let sub = simple_jaxpr();
    let x = Var::new(scalar_aval());
    let y1 = Var::new(scalar_aval());
    let y2 = Var::new(scalar_aval());
    let mut params = IndexMap::new();
    params.insert("call_jaxpr".to_owned(), Arc::new(sub) as CoreIrValue);
    let params = Arc::new(std::sync::RwLock::new(params));
    let jaxpr = Jaxpr::new_normal(
        &EmptyCtxProvider,
        Vec::new(),
        vec![x.clone()],
        vec![Atom::Var(y2.clone())],
        vec![
            new_jaxpr_eqn(
                vec![Atom::Var(x.clone())],
                vec![y1.clone()],
                PrimitiveRef::from(&call),
                params.clone(),
                Effects::new(),
                Some(new_source_info()),
                ctx(),
            ),
            new_jaxpr_eqn(
                vec![Atom::Var(y1)],
                vec![y2],
                PrimitiveRef::from(&call),
                params,
                Effects::new(),
                Some(new_source_info()),
                ctx(),
            ),
        ],
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap();
    let settings = JaxprPpSettings::default();
    let rendered = pp_toplevel_jaxpr(&jaxpr, &settings).unwrap().to_string();
    assert!(rendered.starts_with("let jaxpr = { lambda"), "{rendered}");
    assert!(rendered.contains("call_jaxpr=jaxpr"), "{rendered}");
}

struct ProviderAdd;

impl jax::_src::core::PrimitiveProvider for ProviderAdd {
    fn name(&self) -> Result<String, SourceError> {
        Ok("prov_add".to_owned())
    }
}

#[test]
fn provider_backed_primitive_names_are_printed() {
    let reference = PrimitiveRef::new(ProviderAdd);
    let x = Var::new(scalar_aval());
    let y = Var::new(scalar_aval());
    let jaxpr = Jaxpr::new_normal(
        &EmptyCtxProvider,
        Vec::new(),
        vec![x.clone()],
        vec![Atom::Var(y.clone())],
        vec![new_jaxpr_eqn(
            vec![Atom::Var(x)],
            vec![y],
            reference,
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
    let rendered = pp_jaxpr(
        &jaxpr,
        &JaxprPpContext::new(None),
        &JaxprPpSettings::default(),
    )
    .unwrap()
    .to_string();
    assert!(rendered.contains("prov_add"), "{rendered}");
    assert!(!rendered.contains("<primitive>"), "{rendered}");
}

#[test]
fn hoisted_shared_jaxprs_keep_discovery_order() {
    let call = Primitive::new("call");
    let sub_a = simple_jaxpr();
    let sub_b = simple_jaxpr();
    let x = Var::new(scalar_aval());
    let y = Var::new(scalar_aval());
    let mut params_a = IndexMap::new();
    params_a.insert("call_jaxpr".to_owned(), Arc::new(sub_a) as CoreIrValue);
    let params_a = Arc::new(std::sync::RwLock::new(params_a));
    let mut params_b = IndexMap::new();
    params_b.insert("call_jaxpr".to_owned(), Arc::new(sub_b) as CoreIrValue);
    let params_b = Arc::new(std::sync::RwLock::new(params_b));
    let mut vars = vec![x.clone()];
    let mut eqns = Vec::new();
    for (index, params) in [params_a.clone(), params_a, params_b.clone(), params_b]
        .into_iter()
        .enumerate()
    {
        let out = Var::new(scalar_aval());
        eqns.push(new_jaxpr_eqn(
            vec![Atom::Var(vars.last().expect("input").clone())],
            vec![out.clone()],
            PrimitiveRef::from(&call),
            params,
            Effects::new(),
            Some(new_source_info()),
            ctx(),
        ));
        vars.push(out);
        let _ = index;
    }
    let jaxpr = Jaxpr::new_normal(
        &EmptyCtxProvider,
        Vec::new(),
        vec![x],
        vec![Atom::Var(y)],
        eqns,
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap();
    let settings = JaxprPpSettings::default();
    let first = pp_toplevel_jaxpr(&jaxpr, &settings).unwrap().to_string();
    for _ in 0..3 {
        assert_eq!(
            pp_toplevel_jaxpr(&jaxpr, &settings).unwrap().to_string(),
            first
        );
    }
    // First-discovered jaxpr keeps the bare name; the second gets the suffix.
    let first_def = first.find("let jaxpr =").expect("first definition");
    let second_def = first.find("let jaxpr1 =").expect("second definition");
    assert!(first_def < second_def, "{first}");
    assert!(first.contains("call_jaxpr=jaxpr1"), "{first}");
}
