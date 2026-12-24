use std::any::Any;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use indexmap::IndexMap;
use jax::_src::core::{
    AbstractValue, AbstractValueRef, CoreIrValue, SourceError, SourceErrorClass,
};
use jax::_src::linear_util::{
    DebugInfo, ResultPaths, TransformGenerator, WrappedCallable, WrappedFunCache, annotate,
    transformation, transformation_with_aux, transformation_with_aux2, transformation2, wrap_init,
};
use jax::_src::tree_util::RustTreeAuxValue;

#[derive(Clone)]
struct DummyAval;

impl AbstractValue for DummyAval {
    fn source_repr(&self) -> Result<String, SourceError> {
        Ok("i32[]".to_owned())
    }
}

fn hash_of<T: Hash>(value: &T) -> u64 {
    let mut h = DefaultHasher::new();
    value.hash(&mut h);
    h.finish()
}

#[test]
fn wrapped_fun_stacking_aux_stores_cache_and_equality_work() {
    let core_calls = Arc::new(AtomicUsize::new(0));
    let core_calls_cb = Arc::clone(&core_calls);
    let base_fn: WrappedCallable = Arc::new(move |args, kwargs| {
        core_calls_cb.fetch_add(1, Ordering::SeqCst);
        let x = *(&*args[0] as &dyn Any).downcast_ref::<i32>().unwrap();
        let bias = kwargs
            .get("bias")
            .and_then(|v| (&**v as &dyn Any).downcast_ref::<i32>())
            .copied()
            .unwrap_or(0);
        Ok(Arc::new(x + bias) as CoreIrValue)
    });

    let mut params = IndexMap::new();
    params.insert(
        "bias".to_owned(),
        (Arc::new(10_i32) as CoreIrValue, RustTreeAuxValue::new(10_i32)),
    );
    let dbg = DebugInfo::new(
        "jit",
        "f",
        Some(vec!["x".to_owned()]),
        ResultPaths::known(["result"]),
    );

    let wf = wrap_init("f", Arc::clone(&base_fn), Some(params.clone()), dbg.clone());
    // wrap_init resets result_paths to Unknown, matching upstream.
    assert!(matches!(
        wf.debug_info().result_paths(),
        ResultPaths::Unknown
    ));

    let wf_macro =
        jax::macros::_src::linear_util::wrap_init!("f", Arc::clone(&base_fn), Some(params), dbg);
    assert_eq!(wf, wf_macro);
    assert_eq!(hash_of(&wf), hash_of(&wf_macro));

    // Stack two transforms: transform1 doubles input, transform2 adds static offset and stores aux.
    let gen_double: TransformGenerator = Arc::new(|next, _store, _static_args, args, kwargs| {
        let x = *(&*args[0] as &dyn Any).downcast_ref::<i32>().unwrap();
        next(&[Arc::new(x * 2)], kwargs)
    });
    let gen_aux: TransformGenerator = Arc::new(|next, store, static_args, args, kwargs| {
        let offset = *static_args[0].downcast_ref::<i32>().unwrap();
        let x = *(&*args[0] as &dyn Any).downcast_ref::<i32>().unwrap();
        let out = next(&[Arc::new(x + offset)], kwargs)?;
        if let Some(store) = store {
            store
                .store_val(Arc::new(format!("aux:{offset}")))
                .map_err(|e| SourceError::new(SourceErrorClass::RuntimeError, e.to_string()))?;
        }
        Ok(out)
    });

    let wf1 = transformation2(1, "double", gen_double, &wf, Vec::new());
    let (wf2, aux_thunk) = transformation_with_aux2(
        2,
        "add_offset",
        Arc::clone(&gen_aux),
        &wf1,
        vec![RustTreeAuxValue::new(3_i32)],
        false,
        true,
    );
    // unk_names = true clears arg_names too.
    assert!(wf2.debug_info().arg_names().is_none());

    let aval = AbstractValueRef::new(DummyAval);
    let annotated =
        jax::macros::_src::linear_util::annotate!(&wf2, Some(vec![aval.clone()])).unwrap();
    // Second annotate fails because in_type is already set.
    assert_eq!(
        annotate(&annotated, Some(vec![aval])).unwrap_err().class,
        SourceErrorClass::AssertionError
    );

    // Evaluate with cache: miss computes ((5 + 3) * 2) + 10 = 26 and populates aux store;
    // hit with fresh WrappedFun sharing transforms populates its aux store without calling core.
    let cache = WrappedFunCache::new();
    let ans1 = cache
        .call_cached(
            &annotated,
            vec![RustTreeAuxValue::new("shape")],
            RustTreeAuxValue::none(),
            |f| f.call_wrapped(&[Arc::new(5_i32)], &IndexMap::new()),
        )
        .unwrap();
    assert_eq!(*(&*ans1 as &dyn Any).downcast_ref::<i32>().unwrap(), 26);
    assert_eq!(core_calls.load(Ordering::SeqCst), 1);
    assert_eq!(
        (&**aux_thunk().unwrap() as &dyn Any)
            .downcast_ref::<String>()
            .unwrap(),
        "aux:3"
    );

    // Fresh wrapped instance with same f + transforms + in_type hits cache & populates its own store.
    let (_, aux_thunk2) = transformation_with_aux2(
        2,
        "add_offset",
        gen_aux,
        &wf1,
        vec![RustTreeAuxValue::new(3_i32)],
        false,
        true,
    );
    let wf2_fresh = transformation_with_aux2(
        2,
        "add_offset",
        Arc::new(|_, _, _, _, _| unreachable!()),
        &wf1,
        vec![RustTreeAuxValue::new(3_i32)],
        false,
        true,
    );
    let annotated2 = annotate(
        &wf2_fresh.0,
        annotated.in_type().map(|slice| slice.to_vec()),
    )
    .unwrap();
    let ans2 = cache
        .call_cached(
            &annotated2,
            vec![RustTreeAuxValue::new("shape")],
            RustTreeAuxValue::none(),
            |_| unreachable!("cache hit must not call compute"),
        )
        .unwrap();
    assert_eq!(*(&*ans2 as &dyn Any).downcast_ref::<i32>().unwrap(), 26);
    assert_eq!(core_calls.load(Ordering::SeqCst), 1);
    assert_eq!(
        (&**wf2_fresh.1().unwrap() as &dyn Any)
            .downcast_ref::<String>()
            .unwrap(),
        "aux:3"
    );
    let _ = aux_thunk2;
    cache.evict_function(wf.f_id());
    cache.cache_clear();
}

#[test]
fn linear_util_legacy_transform_entrypoints_use_typed_callback_boundary() {
    let base: WrappedCallable = Arc::new(|args, _| Ok(Arc::clone(&args[0])));
    let dbg = DebugInfo::new("jit", "f", None, ResultPaths::Unknown);
    let fun = wrap_init("f", base, None, dbg);
    let add_one: TransformGenerator = Arc::new(|next, _store, _static, args, kwargs| {
        let value = *(&*args[0] as &dyn Any).downcast_ref::<i32>().unwrap();
        next(&[Arc::new(value + 1)], kwargs)
    });

    let transformed = transformation(1, "add_one", Arc::clone(&add_one), &fun, Vec::new());
    let aux_transformed = transformation_with_aux(2, "add_one_aux", add_one, &fun, Vec::new());
    let kwargs = IndexMap::new();
    let first = transformed.call_wrapped(&[Arc::new(4_i32)], &kwargs).unwrap();
    let second = aux_transformed.call_wrapped(&[Arc::new(4_i32)], &kwargs).unwrap();
    assert_eq!(*(&*first as &dyn Any).downcast_ref::<i32>().unwrap(), 5);
    assert_eq!(*(&*second as &dyn Any).downcast_ref::<i32>().unwrap(), 5);
}
