use std::any::Any;
use std::sync::Arc;

use indexmap::IndexMap;
use jax::_src::core::{
    AbstractFuture, AbstractToken, AbstractValue, AbstractValueRef, Atom, CoreIrError, CoreIrValue,
    DropVar, Jaxpr, JaxprConstructionRuntime, JaxprEqn, JaxprEqnContext, JaxprEqnContextProvider,
    JaxprParams, JaxprTypeError, JaxprTypecheckProvider, Literal, ManualAxisType, MemorySpace,
    Primitive, ShapedArray, SourceError, Token, Var, abstract_token, check_jaxpr, get_token_aval,
    new_jaxpr_eqn, primal_dtype_to_tangent_dtype, primitive_ref, register_custom_typecheck,
};
use jax::_src::dtypes::DType;
use jax::_src::effects::{Effect, EffectValue, Effects, JaxprInputEffectClass};
use jax::_src::linear_util::{DebugInfo, ResultPaths};

struct EmptyCtxProvider;

impl JaxprEqnContextProvider for EmptyCtxProvider {
    fn current_xla_metadata(&self) -> Result<Option<Vec<(String, CoreIrValue)>>, SourceError> {
        Ok(None)
    }

    fn jaxpr_eqn_ctx_values(&self) -> Result<Vec<CoreIrValue>, SourceError> {
        Ok(Vec::new())
    }
}

struct TestRuntime;

impl JaxprConstructionRuntime for TestRuntime {
    fn enable_checks(&self) -> bool {
        false
    }
}

#[derive(Default)]
struct TestTypecheckProvider {
    allow_refs_return: bool,
}

impl JaxprTypecheckProvider for TestTypecheckProvider {
    fn typecheck(&self, aval: &AbstractValueRef, val: &CoreIrValue) -> bool {
        let Some(s) = aval.source_repr().ok() else {
            return false;
        };
        if s.contains("float32") {
            val.downcast_ref::<f32>().is_some()
        } else if s.contains("int32") {
            val.downcast_ref::<i32>().is_some()
        } else {
            true
        }
    }

    fn is_abstract_ref(&self, aval: &AbstractValueRef) -> bool {
        aval.source_repr()
            .is_ok_and(|repr| repr.starts_with("TestRef{"))
    }

    fn mutable_array_checks(&self) -> bool {
        !self.allow_refs_return
    }

    fn abstract_eval_eqn(
        &self,
        eqn: &JaxprEqn,
        in_avals: &[AbstractValueRef],
    ) -> Result<(Vec<AbstractValueRef>, Effects), JaxprTypeError> {
        let _ = eqn;
        Ok((vec![in_avals[0].clone()], Effects::new()))
    }
}

#[derive(Clone, Debug)]
struct TestRefAval(AbstractValueRef);

impl AbstractValue for TestRefAval {
    fn source_repr(&self) -> Result<String, SourceError> {
        Ok(format!("TestRef{{{}}}", self.0.source_repr()?))
    }
}

#[derive(Clone, Debug)]
struct TestEffect;

impl Effect for TestEffect {
    fn value_eq(&self, other: &dyn Effect) -> bool {
        (other as &dyn Any).downcast_ref::<Self>().is_some()
    }

    fn value_hash(&self) -> Option<u64> {
        Some(0x0054_4553_5445_4646)
    }
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct TestIdxInputEffect(usize);

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct TestVarInputEffect(Var);

impl Effect for TestIdxInputEffect {
    fn value_eq(&self, other: &dyn Effect) -> bool {
        (other as &dyn Any)
            .downcast_ref::<Self>()
            .is_some_and(|other| self == other)
    }

    fn value_hash(&self) -> Option<u64> {
        Some(self.0 as u64 ^ 0x001D_EA00_0000_0001)
    }

    fn jaxpr_input_atom_effect(&self) -> Option<&dyn JaxprInputEffectClass<Input = usize>> {
        Some(self)
    }
}

impl JaxprInputEffectClass for TestIdxInputEffect {
    type Input = usize;

    fn source_class_id(&self) -> std::any::TypeId {
        std::any::TypeId::of::<Self>()
    }

    fn input(&self) -> &Self::Input {
        &self.0
    }

    fn replace_input(&self, input: Self::Input) -> Self {
        Self(input)
    }

    fn with_input_var(&self, var: &Var) -> Option<EffectValue> {
        Some(EffectValue::new(TestVarInputEffect(var.clone())))
    }
}

impl Effect for TestVarInputEffect {
    fn value_eq(&self, other: &dyn Effect) -> bool {
        (other as &dyn Any)
            .downcast_ref::<Self>()
            .is_some_and(|other| self == other)
    }

    fn value_hash(&self) -> Option<u64> {
        Some(self.0.allocation_id() as u64 ^ 0x001D_EA00_0000_0002)
    }

    fn jaxpr_input_effect_var(&self) -> Option<&dyn JaxprInputEffectClass<Input = Var>> {
        Some(self)
    }
}

impl JaxprInputEffectClass for TestVarInputEffect {
    type Input = Var;

    fn source_class_id(&self) -> std::any::TypeId {
        std::any::TypeId::of::<Self>()
    }

    fn input(&self) -> &Self::Input {
        &self.0
    }

    fn replace_input(&self, input: Self::Input) -> Self {
        Self(input)
    }

    fn with_input_index(&self, index: usize) -> Option<EffectValue> {
        Some(EffectValue::new(TestIdxInputEffect(index)))
    }
}

fn empty_params() -> JaxprParams {
    Arc::new(std::sync::RwLock::new(IndexMap::new()))
}

fn test_debug_info() -> DebugInfo {
    DebugInfo::new("check_test", "f test.py:1", None, ResultPaths::Unknown)
}

#[test]
fn shaped_array_token_future_and_macros() {
    assert_eq!(
        primal_dtype_to_tangent_dtype(DType::Float32),
        DType::Float32
    );
    assert_eq!(
        primal_dtype_to_tangent_dtype(DType::Complex64),
        DType::Complex64
    );
    assert_eq!(primal_dtype_to_tangent_dtype(DType::Int32), DType::Float0);
    assert_eq!(
        jax::macros::_src::core::primal_dtype_to_tangent_dtype!(DType::Bool),
        DType::Float0
    );

    let mat = ManualAxisType {
        varying: vec!["x".to_owned()],
        unreduced: vec!["y".to_owned()],
        reduced: vec!["z".to_owned()],
    };
    let arr = ShapedArray::new([2, 3], DType::Float32, true)
        .with_memory_space(MemorySpace::Host)
        .with_manual_axis_type(mat.clone());
    assert_eq!(arr.shape(), &[2, 3]);
    assert_eq!(arr.ndim(), 2);
    assert_eq!(arr.size(), 6);
    assert_eq!(arr.str_short(false, false), "float32<host>[2,3]");
    assert_eq!(arr.str_short(true, false), "f32<host>[2,3]");
    assert_eq!(arr.to_string(), "~float32<host>[2,3]");

    let empty_arr = ShapedArray::new([2, 0, 5], DType::Int32, false);
    assert_eq!(empty_arr.size(), 0);
    assert!(empty_arr.mat().is_empty());

    let aval_ref = AbstractValueRef::new(arr.clone());
    assert_eq!(aval_ref.downcast_ref::<ShapedArray>(), Some(&arr));
    assert!(aval_ref.is_high());
    assert_eq!(
        aval_ref.to_ct_aval().unwrap().source_repr().unwrap(),
        "ShapedArray(float32<host>[2,3], weak_type=True)"
    );
    let stripped = aval_ref.strip_weak_type();
    assert_eq!(
        stripped.source_repr().unwrap(),
        "ShapedArray(float32<host>[2,3])"
    );
    let inc = stripped.inc_rank(4, &()).unwrap();
    assert_eq!(inc.str_short(true, false).unwrap(), "f32<host>[4,2,3]");
    let dec = inc.dec_rank(4, &()).unwrap();
    assert_eq!(dec.str_short(true, false).unwrap(), "f32<host>[2,3]");
    assert!(matches!(
        inc.dec_rank(9, &()),
        Err(CoreIrError::ValueError { .. })
    ));

    let tok_a = abstract_token();
    let tok_b = jax::macros::_src::core::abstract_token!();
    assert!(tok_a.ptr_eq(&tok_b));
    assert_eq!(tok_a.str_short(false, false).unwrap(), "Tok");
    assert_eq!(AbstractToken.source_repr().unwrap(), "AbstractToken()");
    let tok_aval = jax::macros::_src::core::get_token_aval!();
    assert_eq!(tok_aval, get_token_aval());
    assert_eq!(tok_aval.shape(), &[0]);
    assert_eq!(tok_aval.dtype(), DType::Bool);

    let token_val = Token::new(Arc::new(1_u8));
    assert!(token_val.buf().downcast_ref::<u8>().is_some());

    let fut = AbstractFuture::new(stripped.clone());
    assert_eq!(fut.str_short(), "AbstractFuture{f32<host>[2,3]}");
    assert_eq!(fut.inner_aval().allocation_id(), stripped.allocation_id());
}

#[test]
fn check_jaxpr_validates_scope_types_effects_and_custom_rules() {
    let runtime = TestRuntime;
    let provider = TestTypecheckProvider::default();
    let ctx = JaxprEqnContext::new(&EmptyCtxProvider).unwrap();
    let f32_aval = AbstractValueRef::new(ShapedArray::new([2], DType::Float32, false));
    let i32_aval = AbstractValueRef::new(ShapedArray::new([2], DType::Int32, false));

    let id_p = Primitive::new("check_id");
    let custom_p = Primitive::new("check_custom");
    let expected_custom = i32_aval.clone();
    register_custom_typecheck(
        &primitive_ref(&custom_p),
        Arc::new(move |_eqn, _in_atoms, _params| {
            Ok((vec![expected_custom.clone()], Effects::new()))
        }),
    );

    let x = Var::new(f32_aval.clone());
    let y = Var::new(f32_aval.clone());
    let z = Var::new(i32_aval.clone());
    let drop_var: Var = DropVar::new(i32_aval.clone()).into();
    let drop_var2: Var = DropVar::new(i32_aval.clone()).into();

    let valid_jaxpr = Jaxpr::new_normal(
        &runtime,
        vec![],
        vec![x.clone()],
        vec![Atom::Var(y.clone()), Atom::Var(z.clone())],
        vec![
            new_jaxpr_eqn(
                vec![Atom::Var(x.clone())],
                vec![y.clone()],
                primitive_ref(&id_p),
                empty_params(),
                Effects::new(),
                None,
                ctx.clone(),
            ),
            new_jaxpr_eqn(
                vec![Atom::Var(y.clone())],
                vec![z.clone()],
                primitive_ref(&custom_p),
                empty_params(),
                Effects::new(),
                None,
                ctx.clone(),
            ),
            new_jaxpr_eqn(
                vec![Atom::Var(y)],
                vec![drop_var],
                primitive_ref(&custom_p),
                empty_params(),
                Effects::new(),
                None,
                ctx.clone(),
            ),
            new_jaxpr_eqn(
                vec![Atom::Var(x.clone())],
                vec![drop_var2],
                primitive_ref(&custom_p),
                empty_params(),
                Effects::new(),
                None,
                ctx.clone(),
            ),
        ],
        Effects::new(),
        Some(test_debug_info()),
        false,
        None,
    )
    .unwrap();
    check_jaxpr(&valid_jaxpr, &provider).unwrap();
    jax::macros::_src::core::check_jaxpr!(&valid_jaxpr, &provider).unwrap();

    // Undefined variable rejected
    let undef = Var::new(f32_aval.clone());
    let bad_scope = Jaxpr::new_normal(
        &runtime,
        vec![],
        vec![],
        vec![Atom::Var(undef)],
        vec![],
        Effects::new(),
        Some(test_debug_info()),
        false,
        None,
    )
    .unwrap();
    assert!(check_jaxpr(&bad_scope, &provider).is_err());

    // Duplicate binding rejected
    let dup = Var::new(f32_aval.clone());
    let bad_dup = Jaxpr::new_normal(
        &runtime,
        vec![],
        vec![x.clone()],
        vec![Atom::Var(dup.clone())],
        vec![
            new_jaxpr_eqn(
                vec![Atom::Var(x.clone())],
                vec![dup.clone()],
                primitive_ref(&id_p),
                empty_params(),
                Effects::new(),
                None,
                ctx.clone(),
            ),
            new_jaxpr_eqn(
                vec![Atom::Var(x.clone())],
                vec![dup],
                primitive_ref(&id_p),
                empty_params(),
                Effects::new(),
                None,
                ctx.clone(),
            ),
        ],
        Effects::new(),
        Some(test_debug_info()),
        false,
        None,
    )
    .unwrap();
    let err_dup = check_jaxpr(&bad_dup, &provider).unwrap_err();
    assert_eq!(err_dup.eqn_idx, Some(1));

    // Literal mismatch rejected
    let bad_lit = Literal::new(Arc::new(7_i32), f32_aval.clone());
    let bad_lit_jaxpr = Jaxpr::new_normal(
        &runtime,
        vec![],
        vec![],
        vec![Atom::Literal(bad_lit)],
        vec![],
        Effects::new(),
        Some(test_debug_info()),
        false,
        None,
    )
    .unwrap();
    assert!(check_jaxpr(&bad_lit_jaxpr, &provider).is_err());

    // Mismatched output type rejected
    let wrong_out = Var::new(i32_aval.clone());
    let bad_type = Jaxpr::new_normal(
        &runtime,
        vec![],
        vec![x.clone()],
        vec![Atom::Var(wrong_out.clone())],
        vec![new_jaxpr_eqn(
            vec![Atom::Var(x.clone())],
            vec![wrong_out],
            primitive_ref(&id_p),
            empty_params(),
            Effects::new(),
            None,
            ctx.clone(),
        )],
        Effects::new(),
        Some(test_debug_info()),
        false,
        None,
    )
    .unwrap();
    assert!(check_jaxpr(&bad_type, &provider).is_err());

    // Returned AbstractRef rejected when mutable_array_checks=true, allowed when false
    let ref_var = Var::new(AbstractValueRef::new(TestRefAval(f32_aval.clone())));
    let ret_ref = Jaxpr::new_normal(
        &runtime,
        vec![],
        vec![ref_var.clone()],
        vec![Atom::Var(ref_var)],
        vec![],
        Effects::new(),
        Some(test_debug_info()),
        false,
        None,
    )
    .unwrap();
    assert!(check_jaxpr(&ret_ref, &provider).is_err());
    check_jaxpr(
        &ret_ref,
        &TestTypecheckProvider {
            allow_refs_return: true,
        },
    )
    .unwrap();

    // Missing effect in jaxpr.effects rejected, valid JaxprInputEffect accepted
    let eff_p = Primitive::new("check_eff");
    let eff_in = x.clone();
    register_custom_typecheck(
        &primitive_ref(&eff_p),
        Arc::new({
            let out_a = f32_aval.clone();
            move |_eqn, _in_atoms, _params| {
                let mut effs = Effects::new();
                effs.insert(EffectValue::new(TestEffect));
                effs.insert(EffectValue::new(TestIdxInputEffect(0)));
                Ok((vec![out_a.clone()], effs))
            }
        }),
    );
    let eff_out = Var::new(f32_aval);
    let mut eqn_effs = Effects::new();
    eqn_effs.insert(EffectValue::new(TestEffect));
    eqn_effs.insert(EffectValue::new(TestIdxInputEffect(0)));

    let missing_jaxpr_eff = Jaxpr::new_normal(
        &runtime,
        vec![],
        vec![eff_in.clone()],
        vec![Atom::Var(eff_out.clone())],
        vec![new_jaxpr_eqn(
            vec![Atom::Var(eff_in.clone())],
            vec![eff_out.clone()],
            primitive_ref(&eff_p),
            empty_params(),
            eqn_effs.clone(),
            None,
            ctx.clone(),
        )],
        Effects::new(),
        Some(test_debug_info()),
        false,
        None,
    )
    .unwrap();
    assert!(check_jaxpr(&missing_jaxpr_eff, &provider).is_err());

    let mut jaxpr_effs = Effects::new();
    jaxpr_effs.insert(EffectValue::new(TestEffect));
    jaxpr_effs.insert(EffectValue::new(TestVarInputEffect(eff_in.clone())));
    let ok_eff = Jaxpr::new_normal(
        &runtime,
        vec![],
        vec![eff_in.clone()],
        vec![Atom::Var(eff_out.clone())],
        vec![new_jaxpr_eqn(
            vec![Atom::Var(eff_in)],
            vec![eff_out],
            primitive_ref(&eff_p),
            empty_params(),
            eqn_effs,
            None,
            ctx,
        )],
        jaxpr_effs,
        Some(test_debug_info()),
        false,
        None,
    )
    .unwrap();
    check_jaxpr(&ok_eff, &provider).unwrap();
}
