//! Source-verified tests for `jax/_src/pallas/fuser/fuser_utils.py`.

use jax::_src::core::{
    CoreIrValue, Jaxpr, JaxprConstructionRuntime, JaxprEqnContextProvider, SourceError,
};
use jax::_src::effects::Effects;
use jax::_src::pallas::fuser::fuser_utils::{jaxpr_all_prims, jaxpr_total_eqns};

struct Ctx;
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
fn fuser_utils_empty_jaxpr_has_no_prims_or_eqns() {
    let j = Jaxpr::new_normal(
        &Ctx,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap();
    assert!(jaxpr_all_prims(&j).unwrap().is_empty());
    assert_eq!(jaxpr_total_eqns(&j).unwrap(), 0);
}

mod compare_and_block_specs {
    use std::sync::Arc;

    use indexmap::IndexMap;
    use jax::_src::core::{
        AbstractValueRef, Atom, CoreIrValue, Effects, Jaxpr, JaxprConstructionRuntime,
        JaxprEqnContext, JaxprEqnContextProvider, Literal, PrimitiveRef, ShapedArray, SourceError,
        Var, new_jaxpr_eqn, primitive,
    };
    use jax::_src::dtypes::DType;
    use jax::_src::pallas::core::{BlockDim, BlockSpec, GridMapIndex, IndexMapFunc};
    use jax::_src::pallas::fuser::fuser_utils::{
        block_spec_with_prefetch, compare_jaxprs, filter_no_block_specs, get_write_indices,
    };
    use jax::_src::state::types::WriteEffect;

    struct Ctx;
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

    fn aval(dtype: DType) -> AbstractValueRef {
        AbstractValueRef::new(ShapedArray::new(Vec::new(), dtype, false))
    }

    fn lit(value: i32, dtype: DType) -> Atom {
        Atom::Literal(Literal::new(
            Arc::new(ndarray::array![value].into_dyn()) as CoreIrValue,
            aval(dtype),
        ))
    }

    fn f32_literal(data: &[f32]) -> Atom {
        Atom::Literal(Literal::new(
            Arc::new(
                ndarray::ArrayD::from_shape_vec(ndarray::IxDyn(&[data.len()]), data.to_vec())
                    .expect("literal shape"),
            ) as CoreIrValue,
            aval(DType::Float32),
        ))
    }

    fn literal_jaxpr(atom: Atom) -> Jaxpr {
        jaxpr(Vec::new(), vec![atom], Vec::new())
    }

    fn eqn_with(
        prim: &PrimitiveRef,
        invars: Vec<Atom>,
        outvars: Vec<Var>,
        effects: Effects,
    ) -> jax::_src::core::JaxprEqn {
        new_jaxpr_eqn(
            invars,
            outvars,
            prim.clone(),
            IndexMap::new(),
            effects,
            Some(jax::_src::source_info_util::new_source_info()),
            JaxprEqnContext::new(&Ctx).unwrap(),
        )
    }

    fn eqn(
        invars: Vec<Atom>,
        outvars: Vec<Var>,
        name: &str,
        effects: Effects,
    ) -> jax::_src::core::JaxprEqn {
        eqn_with(&PrimitiveRef::from(&primitive(name)), invars, outvars, effects)
    }

    fn jaxpr(
        invars: Vec<Var>,
        outvars: Vec<Atom>,
        eqns: Vec<jax::_src::core::JaxprEqn>,
    ) -> Jaxpr {
        Jaxpr::new_normal(
            &Ctx,
            Vec::new(),
            invars,
            outvars,
            eqns,
            Effects::new(),
            None,
            false,
            None,
        )
        .unwrap()
    }

    #[test]
    fn compare_jaxprs_is_insensitive_to_renaming() {
        let add = PrimitiveRef::from(&primitive("add"));
        let build = || {
            let x = Var::new(aval(DType::Int32));
            let y = Var::new(aval(DType::Int32));
            jaxpr(
                vec![x.clone()],
                vec![Atom::Var(y.clone())],
                vec![eqn_with(
                    &add,
                    vec![Atom::Var(x), lit(1, DType::Int32)],
                    vec![y],
                    Effects::new(),
                )],
            )
        };
        let first = build();
        let second = build();
        assert!(compare_jaxprs(&first, &first));
        assert!(compare_jaxprs(&first, &second));

        // Different literal payloads are not equivalent.
        let x = Var::new(aval(DType::Int32));
        let y = Var::new(aval(DType::Int32));
        let different = jaxpr(
            vec![x.clone()],
            vec![Atom::Var(y.clone())],
            vec![eqn_with(
                &add,
                vec![Atom::Var(x), lit(2, DType::Int32)],
                vec![y],
                Effects::new(),
            )],
        );
        assert!(!compare_jaxprs(&first, &different));

        // Different primitive identities are not equivalent even with the same
        // name and operands.
        let x = Var::new(aval(DType::Int32));
        let y = Var::new(aval(DType::Int32));
        let other_name = jaxpr(
            vec![x.clone()],
            vec![Atom::Var(y.clone())],
            vec![eqn(
                vec![Atom::Var(x), lit(1, DType::Int32)],
                vec![y],
                "sub",
                Effects::new(),
            )],
        );
        assert!(!compare_jaxprs(&first, &other_name));

        // Different output avals are not equivalent.
        let x = Var::new(aval(DType::Int32));
        let y = Var::new(aval(DType::Float32));
        let different_aval = jaxpr(
            vec![x.clone()],
            vec![Atom::Var(y.clone())],
            vec![eqn_with(
                &add,
                vec![Atom::Var(x), lit(1, DType::Float32)],
                vec![y],
                Effects::new(),
            )],
        );
        let x = Var::new(aval(DType::Int32));
        let y = Var::new(aval(DType::Int32));
        let baseline = jaxpr(
            vec![x.clone()],
            vec![Atom::Var(y.clone())],
            vec![eqn_with(
                &add,
                vec![Atom::Var(x), lit(1, DType::Int32)],
                vec![y],
                Effects::new(),
            )],
        );
        assert!(!compare_jaxprs(&baseline, &different_aval));
    }

    #[test]
    fn literal_equality_uses_numpy_dtype_shape_and_bytes() {
        // `tobytes()` equality: identical NaN bit patterns are equal.
        assert!(compare_jaxprs(
            &literal_jaxpr(f32_literal(&[f32::NAN])),
            &literal_jaxpr(f32_literal(&[f32::NAN])),
        ));

        // Signed zeros share the floating value but not the bytes.
        assert!(!compare_jaxprs(
            &literal_jaxpr(f32_literal(&[0.0])),
            &literal_jaxpr(f32_literal(&[-0.0])),
        ));

        // The shape is part of the comparison.
        assert!(!compare_jaxprs(
            &literal_jaxpr(f32_literal(&[1.0])),
            &literal_jaxpr(f32_literal(&[1.0, 2.0])),
        ));

        // Equal dtype, shape and bytes remain equivalent.
        assert!(compare_jaxprs(
            &literal_jaxpr(f32_literal(&[1.0, 2.0])),
            &literal_jaxpr(f32_literal(&[1.0, 2.0])),
        ));
    }

    #[test]
    fn write_indices_report_written_invars() {
        let x = Var::new(aval(DType::Int32));
        let y = Var::new(aval(DType::Int32));
        let mut effects = Effects::new();
        effects.insert(WriteEffect::new(0));
        // Build the eqn directly: `new_jaxpr_eqn` resolves ref effects against
        // variable inputs, which the translated index-based effects cannot
        // represent.
        let raw_eqn = jax::_src::core::JaxprEqn::new(
            vec![Atom::Var(x.clone())],
            vec![y],
            PrimitiveRef::from(&primitive("copy")),
            IndexMap::new(),
            effects,
            Arc::new(jax::_src::source_info_util::new_source_info()),
            Arc::new(JaxprEqnContext::new(&Ctx).unwrap()),
        );
        let with_effects = jaxpr(vec![x], Vec::new(), vec![raw_eqn]);
        assert_eq!(
            get_write_indices(&with_effects).into_iter().collect::<Vec<_>>(),
            vec![0]
        );

        let x = Var::new(aval(DType::Int32));
        let y = Var::new(aval(DType::Int32));
        let plain = jaxpr(
            vec![x.clone()],
            vec![Atom::Var(y.clone())],
            vec![eqn(vec![Atom::Var(x)], vec![y], "copy", Effects::new())],
        );
        assert!(get_write_indices(&plain).is_empty());
    }

    #[test]
    fn block_spec_helpers_filter_and_extend_index_maps() {
        let value = Arc::new(ndarray::array![1.0_f32].into_dyn()) as CoreIrValue;
        let spec = BlockSpec::new(vec![BlockDim::Blocked(1)], None);
        let (values, specs) = filter_no_block_specs(
            &[value.clone(), value.clone()],
            &[Some(spec.clone()), None],
        );
        assert!(values[0].is_some());
        assert!(values[1].is_none());
        assert!(specs[0].is_some() && specs[1].is_none());

        // The wrapped index map receives the scalar-prefetch refs appended.
        let mut observed = BlockSpec::new(vec![BlockDim::Blocked(1)], None);
        observed.index_map = Some(IndexMapFunc::new(|args: &[CoreIrValue]| {
            Ok(vec![GridMapIndex::Index(args.len())])
        }));
        let refs = vec![value.clone(), value];
        let wrapped = block_spec_with_prefetch(&[Some(observed)], &refs);
        let map = wrapped[0].as_ref().unwrap().index_map.as_ref().unwrap();
        assert_eq!(map.call(&[]).unwrap(), vec![GridMapIndex::Index(2)]);

        // A spec without an index map is unchanged.
        let plain = BlockSpec::new(vec![BlockDim::Blocked(1)], None);
        let wrapped = block_spec_with_prefetch(&[Some(plain.clone())], &[]);
        assert!(wrapped[0].as_ref().unwrap().index_map.is_none());
    }
}
