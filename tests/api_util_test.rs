use std::any::Any;
use std::collections::BTreeMap;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use indexmap::IndexMap;
use jax::_src::api_util::SourceStrValue;
use jax::_src::api_util::{
    _assert_no_intersection, _ensure_index, _ensure_str, _ensure_str_tuple, _non_static_arg_names,
    _validate_argnames, _validate_argnums, EnsureIndexInput, EnsureIndexOperations,
    EnsureIndexResult, EnsureStrTupleInput, EnsureStrTupleProvider, FunctionSignature,
    HashableWithStrictTypeEquality, InternalFloatingPointError, ParameterKind, ParameterSpec,
    SourceStrIterable, WrapHashably, api_hook, argnums_partial, argnums_partial2, debug_info,
    donation_vector, ensure_inbounds, ensure_index_tuple, ensure_str_tuple, flat_out_axes,
    flatten_axes, flatten_fun, flatten_fun_nokwargs, infer_argnums_and_argnames,
    prepend_static_args, rebase_donate_argnums, resolve_argnums,
};
use jax::_src::config::{
    ConfigParseError, SourceStringInput, SourceStringValue, SourceValueDiagnostic,
};
use jax::_src::core::{
    ConcreteValueProvider, CoreIrValue, JaxprTuple, SourceError, SourceErrorClass,
};
use jax::_src::errors::TracerErrorInfo;
use jax::_src::linear_util::{DebugInfo, ResultPaths, WrappedCallable, wrap_init};
use jax::_src::tree_util::{RustTreeDef, RustTreeDict, RustTreeNone, RustTreeTuple, tree_flatten};
use jax::_src::util::{AxisError, AxisSequence, IndexProtocol, PyArgsMaskIter, SourceStrProtocol};
use num_bigint::BigInt;

fn hash_of<T: Hash>(v: &T) -> u64 {
    let mut h = DefaultHasher::new();
    v.hash(&mut h);
    h.finish()
}

#[derive(Clone)]
struct IndexProbe {
    result: Result<BigInt, (SourceErrorClass, &'static str)>,
    calls: Arc<AtomicUsize>,
}

impl IndexProtocol for IndexProbe {
    fn source_index(&self) -> Result<BigInt, jax::_src::core::SourceError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.result
            .clone()
            .map_err(|(class, message)| jax::_src::core::SourceError::new(class, message))
    }
}

struct IndexSequence {
    items: Vec<IndexProbe>,
}

impl AxisSequence for IndexSequence {
    fn visit_indices(
        &self,
        visit: &mut dyn FnMut(&dyn IndexProtocol) -> Result<(), AxisError>,
    ) -> Result<(), AxisError> {
        for item in &self.items {
            visit(item)?;
        }
        Ok(())
    }
}

struct IndexOperations {
    index_calls: Arc<AtomicUsize>,
    visit_calls: Arc<AtomicUsize>,
}

impl EnsureIndexOperations for IndexOperations {
    fn source_index(&self, value: &CoreIrValue) -> Result<BigInt, SourceError> {
        self.index_calls.fetch_add(1, Ordering::SeqCst);
        let any = &**value as &dyn std::any::Any;
        if let Some(probe) = any.downcast_ref::<IndexProbe>() {
            probe.source_index()
        } else {
            Err(SourceError::new(
                SourceErrorClass::TypeError,
                "not a scalar index",
            ))
        }
    }

    fn visit_indices(
        &self,
        value: &CoreIrValue,
        visit: &mut dyn FnMut(&CoreIrValue) -> Result<(), AxisError>,
    ) -> Result<(), AxisError> {
        self.visit_calls.fetch_add(1, Ordering::SeqCst);
        let sequence = (&**value as &dyn std::any::Any)
            .downcast_ref::<IndexSequence>()
            .expect("index sequence");
        for item in &sequence.items {
            let item = Arc::new(item.clone()) as CoreIrValue;
            visit(&item)?;
        }
        Ok(())
    }
}

struct IndexInfo;

impl TracerErrorInfo for IndexInfo {
    fn error_repr(&self) -> Result<String, SourceError> {
        Ok("traced index".to_owned())
    }

    fn source_repr(&self) -> Result<String, SourceError> {
        Ok("traced index".to_owned())
    }
}

struct IndexConcreteProvider {
    tracer: bool,
    concrete: Option<CoreIrValue>,
}

impl ConcreteValueProvider for IndexConcreteProvider {
    fn is_tracer(&self, _value: &CoreIrValue) -> Result<bool, SourceError> {
        Ok(self.tracer)
    }

    fn to_concrete_value(&self, _value: &CoreIrValue) -> Result<Option<CoreIrValue>, SourceError> {
        Ok(self.concrete.clone())
    }

    fn tracer_error_info(
        &self,
        _value: &CoreIrValue,
    ) -> Result<Arc<dyn TracerErrorInfo>, SourceError> {
        Ok(Arc::new(IndexInfo))
    }
}
#[derive(Clone, Copy, Debug)]
enum ProbeKind {
    Exact,
    Subclass,
    Other,
}

#[derive(Clone, Debug)]
struct EnsureStrProbe {
    text: String,
    kind: ProbeKind,
    str_calls: Arc<AtomicUsize>,
    diagnostic_calls: Arc<AtomicUsize>,
    fail_str: bool,
}

impl SourceStringValue for EnsureStrProbe {
    fn source_string_input(&self) -> SourceStringInput<'_> {
        match self.kind {
            ProbeKind::Exact => SourceStringInput::ExactString(&self.text),
            ProbeKind::Subclass => SourceStringInput::StringSubclass(&self.text),
            ProbeKind::Other => SourceStringInput::Other,
        }
    }

    fn source_string_diagnostic(&self) -> Result<SourceValueDiagnostic, ConfigParseError> {
        self.diagnostic_calls.fetch_add(1, Ordering::SeqCst);
        Ok(SourceValueDiagnostic {
            repr: self.text.clone(),
            type_name: "<class 'Probe'>".to_owned(),
        })
    }
}

impl SourceStrValue for EnsureStrProbe {
    fn source_format_empty(&self) -> Result<String, SourceError> {
        if self.fail_str {
            Err(SourceError::new(
                SourceErrorClass::TypeError,
                "probe str failed",
            ))
        } else {
            Ok(self.text.clone())
        }
    }
}
impl SourceStrProtocol for EnsureStrProbe {
    fn source_str(&self) -> Result<String, jax::_src::core::SourceError> {
        self.str_calls.fetch_add(1, Ordering::SeqCst);
        if self.fail_str {
            Err(jax::_src::core::SourceError::new(
                SourceErrorClass::TypeError,
                "probe str failed",
            ))
        } else {
            Ok(self.text.clone())
        }
    }
}

#[derive(Clone, Debug)]
enum ProbeSequenceItem {
    Value(Arc<EnsureStrProbe>),
    IterationError,
}

#[derive(Debug)]
struct EnsureStrSequence {
    items: Vec<ProbeSequenceItem>,
}

impl SourceStrIterable for EnsureStrSequence {
    type Item = Arc<EnsureStrProbe>;

    fn source_iter(&self) -> Result<PyArgsMaskIter<'_, Self::Item>, jax::_src::core::SourceError> {
        Ok(Box::new(self.items.iter().cloned().map(
            |item| match item {
                ProbeSequenceItem::Value(value) => Ok(value),
                ProbeSequenceItem::IterationError => Err(jax::_src::core::SourceError::new(
                    SourceErrorClass::TypeError,
                    "probe is not iterable",
                )),
            },
        )))
    }
}

#[derive(Debug)]
struct FormatProbe {
    format: &'static str,
    string: &'static str,
    fail_format: bool,
}

impl SourceStringValue for FormatProbe {
    fn source_string_input(&self) -> SourceStringInput<'_> {
        SourceStringInput::Other
    }

    fn source_string_diagnostic(&self) -> Result<SourceValueDiagnostic, ConfigParseError> {
        Ok(SourceValueDiagnostic {
            repr: "format-probe".to_owned(),
            type_name: "<class 'FormatProbe'>".to_owned(),
        })
    }
}

impl SourceStrProtocol for FormatProbe {
    fn source_str(&self) -> Result<String, SourceError> {
        Ok(self.string.to_owned())
    }
}

impl SourceStrValue for FormatProbe {
    fn source_format_empty(&self) -> Result<String, SourceError> {
        if self.fail_format {
            Err(SourceError::new(
                SourceErrorClass::TypeError,
                "format failed",
            ))
        } else {
            Ok(self.format.to_owned())
        }
    }
}

#[derive(Debug)]
enum TupleValue {
    Probe(Arc<EnsureStrProbe>),
    Sequence(Arc<EnsureStrSequence>),
}

struct RejectingTupleProvider;

impl EnsureStrTupleProvider<TupleValue> for RejectingTupleProvider {
    fn is_string(&self, value: &TupleValue) -> Result<bool, SourceError> {
        Ok(matches!(
            value,
            TupleValue::Probe(probe)
                if matches!(
                    probe.source_string_input(),
                    SourceStringInput::ExactString(_) | SourceStringInput::StringSubclass(_)
                )
        ))
    }

    fn ensure_string(&self, _value: TupleValue) -> Result<TupleValue, SourceError> {
        Err(SourceError::new(
            SourceErrorClass::TypeError,
            "scalar conversion must not run",
        ))
    }

    fn source_iter<'a>(
        &'a self,
        value: &'a TupleValue,
    ) -> Result<PyArgsMaskIter<'a, TupleValue>, SourceError> {
        TupleProvider.source_iter(value)
    }
}
struct TupleProvider;

impl EnsureStrTupleProvider<TupleValue> for TupleProvider {
    fn is_string(&self, value: &TupleValue) -> Result<bool, SourceError> {
        Ok(matches!(
            value,
            TupleValue::Probe(probe)
                if matches!(
                    probe.source_string_input(),
                    SourceStringInput::ExactString(_) | SourceStringInput::StringSubclass(_)
                )
        ))
    }

    fn ensure_string(&self, value: TupleValue) -> Result<TupleValue, SourceError> {
        match value {
            TupleValue::Probe(probe) => _ensure_str(probe).map(TupleValue::Probe),
            TupleValue::Sequence(_) => Err(SourceError::new(
                SourceErrorClass::TypeError,
                "sequence is not a string",
            )),
        }
    }

    fn source_iter<'a>(
        &'a self,
        value: &'a TupleValue,
    ) -> Result<PyArgsMaskIter<'a, TupleValue>, SourceError> {
        match value {
            TupleValue::Sequence(sequence) => Ok(Box::new(
                sequence
                    .source_iter()?
                    .map(|item| item.map(TupleValue::Probe)),
            )),
            TupleValue::Probe(_) => Err(SourceError::new(
                SourceErrorClass::TypeError,
                "probe is not iterable",
            )),
        }
    }
}
fn leaf_i64(v: &CoreIrValue) -> i64 {
    *(&**v as &dyn Any).downcast_ref::<i64>().unwrap()
}

#[test]
fn ensure_helpers_and_inbounds_work() {
    assert_eq!(ensure_index_tuple(-1_isize), vec![-1]);
    assert_eq!(ensure_index_tuple(&[0_isize, 2][..]), vec![0, 2]);
    assert_eq!(ensure_str_tuple("alpha"), vec!["alpha".to_owned()]);
    assert_eq!(
        ensure_str_tuple(&["a", "b"][..]),
        vec!["a".to_owned(), "b".to_owned()]
    );

    assert_eq!(
        ensure_inbounds(false, 4, &[-1, 0, -4]).unwrap(),
        vec![3, 0, 0]
    );
    assert_eq!(ensure_inbounds(true, 3, &[-5, 1, 9]).unwrap(), vec![1]);
    let err = ensure_inbounds(false, 2, &[2]).unwrap_err();
    assert_eq!(err.class, SourceErrorClass::ValueError);
    assert!(err.message.contains("len(args) == 2"));
}

#[test]
fn source_ensure_index_concretizes_before_index_and_falls_back_lazily() {
    let operations = IndexOperations {
        index_calls: Arc::new(AtomicUsize::new(0)),
        visit_calls: Arc::new(AtomicUsize::new(0)),
    };
    let scalar = Arc::new(IndexProbe {
        result: Ok(BigInt::from(7_i32)),
        calls: Arc::new(AtomicUsize::new(0)),
    }) as CoreIrValue;
    let provider = IndexConcreteProvider {
        tracer: false,
        concrete: None,
    };
    assert!(matches!(
        _ensure_index(EnsureIndexInput::new(&scalar, &provider, &operations)).unwrap(),
        EnsureIndexResult::Scalar(value) if value == BigInt::from(7_i32)
    ));
    assert_eq!(operations.index_calls.load(Ordering::SeqCst), 1);
    assert_eq!(operations.visit_calls.load(Ordering::SeqCst), 0);

    let first_calls = Arc::new(AtomicUsize::new(0));
    let later_calls = Arc::new(AtomicUsize::new(0));
    let sequence = Arc::new(IndexSequence {
        items: vec![
            IndexProbe {
                result: Err((SourceErrorClass::TypeError, "bad first item")),
                calls: Arc::clone(&first_calls),
            },
            IndexProbe {
                result: Ok(BigInt::from(9_i32)),
                calls: Arc::clone(&later_calls),
            },
        ],
    }) as CoreIrValue;
    let sequence_probe = Arc::new(IndexProbe {
        result: Err((SourceErrorClass::TypeError, "not a scalar index")),
        calls: Arc::new(AtomicUsize::new(0)),
    }) as CoreIrValue;
    let sequence_provider = IndexConcreteProvider {
        tracer: true,
        concrete: Some(Arc::clone(&sequence)),
    };
    let error = _ensure_index(EnsureIndexInput::new(
        &sequence_probe,
        &sequence_provider,
        &operations,
    ))
    .unwrap_err();
    assert_eq!(error.message, "bad first item");
    assert_eq!(first_calls.load(Ordering::SeqCst), 1);
    assert_eq!(later_calls.load(Ordering::SeqCst), 0);

    let rejected = Arc::new(()) as CoreIrValue;
    let rejected_provider = IndexConcreteProvider {
        tracer: true,
        concrete: None,
    };
    let before_index = operations.index_calls.load(Ordering::SeqCst);
    let before_visit = operations.visit_calls.load(Ordering::SeqCst);
    let error = _ensure_index(EnsureIndexInput::new(
        &rejected,
        &rejected_provider,
        &operations,
    ))
    .unwrap_err();
    assert_eq!(error.class, SourceErrorClass::ConcretizationTypeError);
    assert!(
        error
            .message
            .contains("expected a static index or sequence of indices.")
    );
    assert_eq!(operations.index_calls.load(Ordering::SeqCst), before_index);
    assert_eq!(operations.visit_calls.load(Ordering::SeqCst), before_visit);

    let non_type = Arc::new(IndexProbe {
        result: Err((SourceErrorClass::ValueError, "provider failure")),
        calls: Arc::new(AtomicUsize::new(0)),
    }) as CoreIrValue;
    let non_type_provider = IndexConcreteProvider {
        tracer: false,
        concrete: None,
    };
    let error = jax::macros::_src::api_util::_ensure_index!(EnsureIndexInput::new(
        &non_type,
        &non_type_provider,
        &operations,
    ))
    .unwrap_err();
    assert_eq!(error.class, SourceErrorClass::ValueError);
    assert_eq!(error.message, "provider failure");

    let concrete_scalar = Arc::new(IndexProbe {
        result: Ok(BigInt::from(3_i32)),
        calls: Arc::new(AtomicUsize::new(0)),
    }) as CoreIrValue;
    let tracer = Arc::new(()) as CoreIrValue;
    let concrete_provider = IndexConcreteProvider {
        tracer: true,
        concrete: Some(concrete_scalar),
    };
    assert_eq!(
        jax::macros::_src::api_util::_ensure_index_tuple!(EnsureIndexInput::new(
            &tracer,
            &concrete_provider,
            &operations,
        ))
        .unwrap(),
        vec![BigInt::from(3_i32)]
    );
}
#[test]
fn source_ensure_str_classifies_lazily_and_short_circuits_iteration() {
    let formatted = FormatProbe {
        format: "formatted value",
        string: "string value",
        fail_format: false,
    };
    assert_eq!(
        _ensure_str(&formatted).unwrap_err().message,
        "argument is not a string: formatted value"
    );
    let format_failure = FormatProbe {
        format: "ignored",
        string: "wrong fallback",
        fail_format: true,
    };
    let error = _ensure_str(&format_failure).unwrap_err();
    assert_eq!(error.class, SourceErrorClass::TypeError);
    assert_eq!(error.message, "format failed");
    let exact_calls = Arc::new(AtomicUsize::new(0));
    let exact = EnsureStrProbe {
        text: "exact".to_owned(),
        kind: ProbeKind::Exact,
        str_calls: Arc::clone(&exact_calls),
        diagnostic_calls: Arc::new(AtomicUsize::new(0)),
        fail_str: true,
    };
    let exact_result = _ensure_str(&exact).unwrap();
    assert!(std::ptr::eq(exact_result, &exact));
    assert_eq!(exact_calls.load(Ordering::SeqCst), 0);
    let macro_exact = jax::macros::_src::api_util::_ensure_str!(&exact).unwrap();
    assert_eq!(macro_exact.text.as_ptr(), exact.text.as_ptr());

    let subclass_calls = Arc::new(AtomicUsize::new(0));
    let subclass = EnsureStrProbe {
        text: "subclass".to_owned(),
        kind: ProbeKind::Subclass,
        str_calls: Arc::clone(&subclass_calls),
        diagnostic_calls: Arc::new(AtomicUsize::new(0)),
        fail_str: true,
    };
    let subclass_result = _ensure_str(&subclass).unwrap();
    assert_eq!(subclass_result.text.as_ptr(), subclass.text.as_ptr());
    assert_eq!(subclass_calls.load(Ordering::SeqCst), 0);

    let rejected_calls = Arc::new(AtomicUsize::new(0));
    let rejected = EnsureStrProbe {
        text: "converted".to_owned(),
        kind: ProbeKind::Other,
        str_calls: Arc::clone(&rejected_calls),
        diagnostic_calls: Arc::new(AtomicUsize::new(0)),
        fail_str: false,
    };
    let rejected_error = _ensure_str(&rejected).unwrap_err();
    assert_eq!(
        rejected_error.message,
        "argument is not a string: converted"
    );
    assert_eq!(rejected_calls.load(Ordering::SeqCst), 0);

    let failing = EnsureStrProbe {
        text: "failure".to_owned(),
        kind: ProbeKind::Other,
        str_calls: Arc::new(AtomicUsize::new(0)),
        diagnostic_calls: Arc::new(AtomicUsize::new(0)),
        fail_str: true,
    };
    assert_eq!(
        _ensure_str(&failing).unwrap_err().message,
        "probe str failed"
    );

    let later_calls = Arc::new(AtomicUsize::new(0));
    let sequence = EnsureStrSequence {
        items: vec![
            ProbeSequenceItem::Value(Arc::new(exact.clone())),
            ProbeSequenceItem::Value(Arc::new(failing)),
            ProbeSequenceItem::Value(Arc::new(EnsureStrProbe {
                text: "later".to_owned(),
                kind: ProbeKind::Exact,
                str_calls: Arc::clone(&later_calls),
                diagnostic_calls: Arc::new(AtomicUsize::new(0)),
                fail_str: true,
            })),
        ],
    };
    assert_eq!(
        _ensure_str_tuple(EnsureStrTupleInput::new(
            TupleValue::Sequence(Arc::new(sequence)),
            &TupleProvider
        ))
        .unwrap_err()
        .message,
        "probe str failed"
    );
    assert_eq!(later_calls.load(Ordering::SeqCst), 0);

    let subclass_handle = Arc::new(subclass.clone());
    let successful_sequence = EnsureStrSequence {
        items: vec![ProbeSequenceItem::Value(Arc::clone(&subclass_handle))],
    };
    let returned = _ensure_str_tuple(EnsureStrTupleInput::new(
        TupleValue::Sequence(Arc::new(successful_sequence)),
        &TupleProvider,
    ))
    .unwrap();
    match &returned[0] {
        TupleValue::Probe(handle) => assert!(Arc::ptr_eq(handle, &subclass_handle)),
        TupleValue::Sequence(_) => panic!("string iterable item remained a sequence"),
    }

    let scalar_returned = _ensure_str_tuple(EnsureStrTupleInput::new(
        TupleValue::Probe(Arc::clone(&subclass_handle)),
        &TupleProvider,
    ))
    .unwrap();
    let scalar_direct = _ensure_str_tuple(EnsureStrTupleInput::new(
        TupleValue::Probe(Arc::clone(&subclass_handle)),
        &RejectingTupleProvider,
    ))
    .unwrap();
    match &scalar_direct[0] {
        TupleValue::Probe(handle) => assert!(Arc::ptr_eq(handle, &subclass_handle)),
        TupleValue::Sequence(_) => panic!("direct string became a sequence"),
    }
    match &scalar_returned[0] {
        TupleValue::Probe(handle) => assert!(Arc::ptr_eq(handle, &subclass_handle)),
        TupleValue::Sequence(_) => panic!("scalar string became a sequence"),
    }

    let iteration_error = EnsureStrSequence {
        items: vec![ProbeSequenceItem::IterationError],
    };
    let error = jax::macros::_src::api_util::_ensure_str_tuple!(EnsureStrTupleInput::new(
        TupleValue::Sequence(Arc::new(iteration_error)),
        &TupleProvider,
    ))
    .unwrap_err();
    assert_eq!(error.class, SourceErrorClass::TypeError);
    assert_eq!(error.message, "probe is not iterable");
}

#[test]
fn hashable_wrappers_enforce_type_and_identity() {
    let h_i32 = HashableWithStrictTypeEquality::from_value(1_i32);
    let h_i64 = HashableWithStrictTypeEquality::from_value(1_i64);
    assert_ne!(h_i32, h_i64);
    assert_eq!(h_i32, HashableWithStrictTypeEquality::from_value(1_i32));

    struct UnhashableObj;
    let u1 = Arc::new(UnhashableObj) as CoreIrValue;
    let u2 = Arc::new(UnhashableObj) as CoreIrValue;
    let w1 = WrapHashably::from_core_value(Arc::clone(&u1));
    let w1_same = WrapHashably::from_core_value(Arc::clone(&u1));
    let w2 = WrapHashably::from_core_value(u2);
    assert!(!w1.is_hashable());
    assert_eq!(w1, w1_same);
    assert_ne!(w1, w2);

    let w_int_a = WrapHashably::from_core_value(Arc::new(7_i64));
    let w_int_b = WrapHashably::from_core_value(Arc::new(7_i64));
    assert!(w_int_a.is_hashable());
    assert_eq!(w_int_a, w_int_b);
    assert_eq!(hash_of(&w_int_a), hash_of(&w_int_b));
}

#[test]
fn flatten_fun_and_nokwargs_round_trip() {
    let f_cb: WrappedCallable = Arc::new(|args, kwargs| {
        let a_pair = (&*args[0] as &dyn Any)
            .downcast_ref::<RustTreeTuple>()
            .unwrap();
        let x = leaf_i64(&a_pair.0[0]);
        let y = leaf_i64(&a_pair.0[1]);
        let scale = leaf_i64(&kwargs["scale"]);
        let mut out_map = BTreeMap::new();
        out_map.insert("sum".to_owned(), Arc::new((x + y) * scale) as CoreIrValue);
        out_map.insert("diff".to_owned(), Arc::new(x - y) as CoreIrValue);
        Ok(Arc::new(RustTreeDict(out_map)) as CoreIrValue)
    });
    let dbg = DebugInfo::new("jit", "f", None, ResultPaths::Unknown);
    let wf = wrap_init("f", f_cb, None, dbg);

    let mut kw_map = BTreeMap::new();
    kw_map.insert("scale".to_owned(), Arc::new(3_i64) as CoreIrValue);
    let example_args = Arc::new(RustTreeTuple(vec![Arc::new(RustTreeTuple(vec![
        Arc::new(10_i64),
        Arc::new(4_i64),
    ]))])) as CoreIrValue;
    let example_in = Arc::new(RustTreeTuple(vec![
        example_args,
        Arc::new(RustTreeDict(kw_map)),
    ])) as CoreIrValue;
    let (flat_in, in_tree) = tree_flatten(&example_in, None).unwrap();

    let (wf_flat, out_tree_thunk) = flatten_fun(&wf, in_tree);
    let out_val = wf_flat.call_wrapped(&flat_in, &IndexMap::new()).unwrap();
    let out_leaves = (&*out_val as &dyn Any)
        .downcast_ref::<JaxprTuple>()
        .unwrap()
        .items();
    // dict keys sorted alphabetically: "diff" = 6, "sum" = 42
    assert_eq!(leaf_i64(&out_leaves[0]), 6);
    assert_eq!(leaf_i64(&out_leaves[1]), 42);
    let out_tree_val = out_tree_thunk().unwrap();
    let out_tree = out_tree_val.downcast_ref::<RustTreeDef>().unwrap();
    assert_eq!(out_tree.num_leaves(), 2);

    // No-kwargs variant
    let f_nokw_cb: WrappedCallable = Arc::new(|args, _kwargs| {
        let x = leaf_i64(&args[0]);
        let y = leaf_i64(&args[1]);
        Ok(Arc::new(RustTreeTuple(vec![Arc::new(x + y), Arc::new(x * y)])) as CoreIrValue)
    });
    let wf_nokw = wrap_init(
        "g",
        f_nokw_cb,
        None,
        DebugInfo::new("jit", "g", None, ResultPaths::Unknown),
    );
    let example_nokw = Arc::new(RustTreeTuple(vec![Arc::new(5_i64), Arc::new(6_i64)])) as CoreIrValue;
    let (flat_nokw, in_tree_nokw) = tree_flatten(&example_nokw, None).unwrap();
    let (wf_nokw_direct, _) = flatten_fun_nokwargs(&wf_nokw, in_tree_nokw.clone());
    assert!(
        wf_nokw_direct
            .call_wrapped(&flat_nokw, &IndexMap::new())
            .is_ok()
    );
    let (wf_nokw_flat, out_nokw_thunk) =
        jax::macros::_src::api_util::flatten_fun_nokwargs!(&wf_nokw, in_tree_nokw);
    let out_nokw = wf_nokw_flat
        .call_wrapped(&flat_nokw, &IndexMap::new())
        .unwrap();
    let leaves_nokw = (&*out_nokw as &dyn Any)
        .downcast_ref::<JaxprTuple>()
        .unwrap()
        .items();
    assert_eq!(leaf_i64(&leaves_nokw[0]), 11);
    assert_eq!(leaf_i64(&leaves_nokw[1]), 30);
    assert!(out_nokw_thunk().is_ok());
}

#[test]
fn argnums_partial_and_prepend_static_args_work() {
    let cb: WrappedCallable = Arc::new(|args, kwargs| {
        let a = leaf_i64(&args[0]);
        let b = leaf_i64(&args[1]);
        let c = leaf_i64(&args[2]);
        let extra = kwargs.get("extra").map(leaf_i64).unwrap_or(0);
        Ok(Arc::new(a * 100 + b * 10 + c + extra) as CoreIrValue)
    });
    let wf = wrap_init(
        "f",
        Arc::clone(&cb),
        None,
        DebugInfo::new("jit", "f", None, ResultPaths::Unknown),
    );
    let args: Vec<CoreIrValue> = vec![Arc::new(2_i64), Arc::new(5_i64), Arc::new(7_i64)];

    let (wf_part, dyn_args) = argnums_partial(&wf, &[0, 2], &args, None, true).unwrap();
    assert_eq!(dyn_args.len(), 2);
    assert_eq!(leaf_i64(&dyn_args[0]), 2);
    assert_eq!(leaf_i64(&dyn_args[1]), 7);
    let res = wf_part.call_wrapped(&dyn_args, &IndexMap::new()).unwrap();
    assert_eq!(leaf_i64(&res), 257);

    // Reusing non-hashable static value without allow flag raises ValueError.
    struct Opaque;
    let bad_args: Vec<CoreIrValue> = vec![Arc::new(2_i64), Arc::new(Opaque)];
    let err = argnums_partial(&wf, &[0], &bad_args, None, true).unwrap_err();
    assert_eq!(err.class, SourceErrorClass::ValueError);
    assert!(err.message.contains("Non-hashable static arguments"));

    // Allowing non-hashable static arg succeeds.
    assert!(argnums_partial(&wf, &[0], &bad_args, None, false).is_ok());

    // argnums_partial2 on raw callable with kwargs
    let mut kw = IndexMap::new();
    kw.insert("extra".to_owned(), Arc::new(1000_i64) as CoreIrValue);
    let (cb_part, dyn2) = argnums_partial2(cb, &[1], &args, kw).unwrap();
    let res2 = cb_part(&dyn2, &IndexMap::new()).unwrap();
    assert_eq!(leaf_i64(&res2), 1257);

    // prepend_static_args
    let wf_pre = prepend_static_args(&wf, vec![Arc::new(9_i64)]);
    let res_pre = wf_pre
        .call_wrapped(&[Arc::new(3_i64), Arc::new(4_i64)], &IndexMap::new())
        .unwrap();
    assert_eq!(leaf_i64(&res_pre), 934);
}

#[test]
fn donation_and_axes_and_signature_helpers_work() {
    assert_eq!(rebase_donate_argnums(&[3, 4], &[0, 1]).unwrap(), vec![1, 2]);
    assert_eq!(
        rebase_donate_argnums(&[], &[]).unwrap(),
        Vec::<usize>::new()
    );
    let err = rebase_donate_argnums(&[1, 3], &[1]).unwrap_err();
    assert_eq!(err.class, SourceErrorClass::ValueError);

    // donation_vector with (args, kwargs)
    let mut kw = BTreeMap::new();
    kw.insert(
        "y".to_owned(),
        Arc::new(RustTreeTuple(vec![Arc::new(1_i64), Arc::new(2_i64)])) as CoreIrValue,
    );
    kw.insert("z".to_owned(), Arc::new(3_i64) as CoreIrValue);
    let args_tuple = Arc::new(RustTreeTuple(vec![
        Arc::new(10_i64),
        Arc::new(RustTreeTuple(vec![Arc::new(20_i64), Arc::new(30_i64)])),
    ])) as CoreIrValue;
    let full = Arc::new(RustTreeTuple(vec![args_tuple, Arc::new(RustTreeDict(kw))])) as CoreIrValue;
    let (_, in_tree) = tree_flatten(&full, None).unwrap();
    let dv = donation_vector(&[1], &["y".to_owned()], &in_tree, true).unwrap();
    // args[0]=1 leaf (false), args[1]=2 leaves (true, true), kw['y']=2 leaves (true, true), kw['z']=1 leaf (false)
    assert_eq!(dv, vec![false, true, true, true, true, false]);

    // flatten_axes with none_leaf_registry and prefix mismatch diagnostics
    let val_tree = Arc::new(RustTreeTuple(vec![
        Arc::new(RustTreeTuple(vec![Arc::new(1_i64), Arc::new(2_i64)])),
        Arc::new(3_i64),
    ])) as CoreIrValue;
    let (_, val_td) = tree_flatten(&val_tree, None).unwrap();
    let axis_tree =
        Arc::new(RustTreeTuple(vec![Arc::new(0_i64), Arc::new(RustTreeNone)])) as CoreIrValue;
    let flat_axes = flatten_axes("vmap in_axes", &val_td, &axis_tree, false, false).unwrap();
    assert_eq!(flat_axes.len(), 3);
    assert_eq!(leaf_i64(&flat_axes[0]), 0);
    assert_eq!(leaf_i64(&flat_axes[1]), 0);
    assert!(flat_axes[2].downcast_ref::<RustTreeNone>().is_some());

    // Single-arg tuple hint when unwrapped non-leaf prefix passed
    let single_arg_tree = Arc::new(RustTreeTuple(vec![Arc::new(RustTreeTuple(vec![
        Arc::new(1_i64),
        Arc::new(2_i64),
    ]))])) as CoreIrValue;
    let (_, single_td) = tree_flatten(&single_arg_tree, None).unwrap();
    let bad_axis = Arc::new(RustTreeTuple(vec![Arc::new(0_i64), Arc::new(0_i64)])) as CoreIrValue;
    let axis_err = flatten_axes("in_axes", &single_td, &bad_axis, false, true).unwrap_err();
    assert_eq!(axis_err.class, SourceErrorClass::ValueError);
    assert!(axis_err.message.contains("singleton tuple"));

    // flat_out_axes
    let wf_out = wrap_init(
        "out_fn",
        Arc::new(|args, _| {
            Ok(Arc::new(RustTreeTuple(vec![
                Arc::new(RustTreeTuple(vec![
                    Arc::clone(&args[0]),
                    Arc::clone(&args[0]),
                ])),
                Arc::clone(&args[0]),
            ])) as CoreIrValue)
        }),
        None,
        DebugInfo::new("pmap", "out_fn", None, ResultPaths::Unknown),
    );
    let out_spec =
        Arc::new(RustTreeTuple(vec![Arc::new(0_i64), Arc::new(RustTreeNone)])) as CoreIrValue;
    let (wf_flat_out, out_spec_thunk) = flat_out_axes(&wf_out, &out_spec).unwrap();
    wf_flat_out
        .call_wrapped(&[Arc::new(9_i64)], &IndexMap::new())
        .unwrap();
    let stored = out_spec_thunk().unwrap();
    let stored_tuple = stored.downcast_ref::<RustTreeTuple>().unwrap();
    assert_eq!(stored_tuple.0.len(), 3);
    assert_eq!(leaf_i64(&stored_tuple.0[0]), 0);
    assert_eq!(leaf_i64(&stored_tuple.0[1]), 0);
    assert!(stored_tuple.0[2].downcast_ref::<RustTreeNone>().is_some());

    // infer_argnums_and_argnames & resolve_argnums
    let sig = FunctionSignature::new(vec![
        ParameterSpec::new("pos_only", ParameterKind::PositionalOnly),
        ParameterSpec::new("x", ParameterKind::PositionalOrKeyword),
        ParameterSpec::new("y", ParameterKind::PositionalOrKeyword),
        ParameterSpec::new("kw_only", ParameterKind::KeywordOnly),
    ]);
    let (nums, names) = infer_argnums_and_argnames(&sig, Some(&[-2]), None);
    assert_eq!(nums, vec![-2]);
    assert_eq!(names, vec!["y".to_owned()]);
    let (nums2, names2) = infer_argnums_and_argnames(&sig, None, Some(&["x".to_owned()]));
    assert_eq!(nums2, vec![1]);
    assert_eq!(names2, vec!["x".to_owned()]);

    let (d_nums, d_names, s_nums, s_names) =
        resolve_argnums("my_fn", Some(&sig), Some(&[1]), None, Some(&[0]), None).unwrap();
    assert_eq!(d_nums, vec![1]);
    assert_eq!(d_names, vec!["x".to_owned()]);
    assert_eq!(s_nums, vec![0]);
    assert_eq!(s_names, Vec::<String>::new());

    // Keyword validation error for positional-only param
    let bad_kw = resolve_argnums(
        "my_fn",
        Some(&sig),
        None,
        None,
        None,
        Some(&["pos_only".to_owned()]),
    )
    .unwrap_err();
    assert_eq!(bad_kw.class, SourceErrorClass::ValueError);
    assert!(bad_kw.message.contains("positional-only"));

    // debug_info with static_argnums masked out
    let mut kw_dbg = IndexMap::new();
    kw_dbg.insert("kw_only".to_owned(), Arc::new(99_i64) as CoreIrValue);
    let dbg = debug_info(
        "jit",
        "my_fn at file.rs:1",
        Some(&sig),
        &[Arc::new(1_i64), Arc::new(2_i64), Arc::new(3_i64)],
        &kw_dbg,
        &[0],
        &[],
        ResultPaths::Unknown,
    )
    .unwrap();
    let arg_names = dbg.arg_names().unwrap();
    assert_eq!(arg_names.as_ref(), &["x", "y", "kw_only"]);

    assert_eq!(api_hook(42, "jit"), 42);
    let fp_err = InternalFloatingPointError::new("nan", "f32");
    assert!(fp_err.to_string().contains("nan"));
}

#[test]
fn source_arg_validation_preserves_bigint_bounds_sets_and_macros() {
    let fixed = FunctionSignature::new(vec![
        ParameterSpec::new("pos_only", ParameterKind::PositionalOnly),
        ParameterSpec::new("value", ParameterKind::PositionalOrKeyword),
    ]);
    let huge = BigInt::from(1_u8) << 200_usize;
    let error =
        _validate_argnums(&fixed, std::slice::from_ref(&huge), "static_argnums").unwrap_err();
    assert_eq!(error.class, SourceErrorClass::ValueError);
    assert_eq!(
        error.message,
        format!(
            "Jitted function has static_argnums=({},), but only accepts 2 positional arguments.",
            huge
        )
    );
    let macro_error = jax::macros::_src::api_util::_validate_argnums!(
        &fixed,
        std::slice::from_ref(&huge),
        "static_argnums"
    )
    .unwrap_err();
    assert_eq!(macro_error.message, error.message);

    let varargs = FunctionSignature::new(vec![ParameterSpec::new(
        "args",
        ParameterKind::VarPositional,
    )]);
    let too_many_digits = BigInt::from(10_u8).pow(4300_u32);
    let digit_limit = _validate_argnums(
        &fixed,
        std::slice::from_ref(&too_many_digits),
        "static_argnums",
    )
    .unwrap_err();
    assert_eq!(digit_limit.class, SourceErrorClass::ValueError);
    assert_eq!(
        digit_limit.message,
        "Exceeds the limit (4300 digits) for integer string conversion; use sys.set_int_max_str_digits() to increase the limit"
    );
    _validate_argnums(
        &varargs,
        std::slice::from_ref(&too_many_digits),
        "donate_argnums",
    )
    .unwrap();

    let positional_error = _validate_argnames(
        &FunctionSignature::new(vec![
            ParameterSpec::new("pos_only", ParameterKind::PositionalOnly),
            ParameterSpec::new("kwargs", ParameterKind::VarKeyword),
        ]),
        &["pos_only".to_owned(), "pos_only".to_owned()],
        "static_argnames",
    )
    .unwrap_err();
    assert_eq!(
        positional_error.message,
        "Jitted function has invalid argnames {'pos_only'} in static_argnames. These are positional-only"
    );
    let positional_macro_error = jax::macros::_src::api_util::_validate_argnames!(
        &FunctionSignature::new(vec![
            ParameterSpec::new("pos_only", ParameterKind::PositionalOnly),
            ParameterSpec::new("kwargs", ParameterKind::VarKeyword),
        ]),
        &["pos_only".to_owned(), "pos_only".to_owned()],
        "static_argnames"
    )
    .unwrap_err();
    assert_eq!(positional_macro_error.message, positional_error.message);

    let static_names = vec!["x".to_owned(), "x".to_owned()];
    let donate_names = vec!["x".to_owned(), "x".to_owned(), "y".to_owned()];
    let intersection = _assert_no_intersection(&static_names, &donate_names).unwrap_err();
    assert_eq!(
        intersection.message,
        "static_argnames and donate_argnames cannot intersect. Argument names {'x'} appear in both static_argnames and donate_argnames"
    );
    let intersection_macro =
        jax::macros::_src::api_util::_assert_no_intersection!(&static_names, &donate_names)
            .unwrap_err();
    assert_eq!(intersection_macro.message, intersection.message);

    let min_error = resolve_argnums(
        "min_fn",
        Some(&fixed),
        Some(&[isize::MIN]),
        None,
        None,
        None,
    )
    .unwrap_err();
    assert!(min_error.message.contains("donate_argnums"));
}

#[test]
fn signatureless_argnums_preserve_unvalidated_negative_indices() {
    let resolved = resolve_argnums(
        "builtin",
        None,
        Some(&[-3, 1]),
        None,
        Some(&[-2]),
        None,
    )
    .unwrap();
    assert_eq!(resolved.0, vec![-3, 1]);
    assert_eq!(resolved.2, vec![-2]);
}

#[test]
fn non_static_arg_names_bind_or_fallback_in_source_order() {
    let signature = FunctionSignature::new(vec![
        ParameterSpec::new("pos_only", ParameterKind::PositionalOnly),
        ParameterSpec::new("x", ParameterKind::PositionalOrKeyword),
        ParameterSpec::new("y", ParameterKind::PositionalOrKeyword).with_default(true),
        ParameterSpec::new("args", ParameterKind::VarPositional),
        ParameterSpec::new("kw_only", ParameterKind::KeywordOnly).with_default(true),
        ParameterSpec::new("kwargs", ParameterKind::VarKeyword),
    ]);
    let mut kwargs = IndexMap::new();
    kwargs.insert("kw_only".to_owned(), Arc::new(4_i64) as CoreIrValue);
    kwargs.insert("extra".to_owned(), Arc::new(5_i64) as CoreIrValue);
    let args = vec![
        Arc::new(1_i64) as CoreIrValue,
        Arc::new(2_i64) as CoreIrValue,
        Arc::new(3_i64) as CoreIrValue,
    ];
    let static_argnums = vec![BigInt::from(0_u8)];
    let names = _non_static_arg_names(
        Some(&signature),
        &args,
        &kwargs,
        &static_argnums,
        &["extra".to_owned()],
    )
    .unwrap();
    assert_eq!(names, vec!["x", "y", "kw_only"]);
    let macro_names = jax::macros::_src::api_util::_non_static_arg_names!(
        Some(&signature),
        &args,
        &kwargs,
        &static_argnums,
        &["extra".to_owned()],
    )
    .unwrap();
    assert_eq!(macro_names, names);

    // Duplicate positional+keyword binding and missing required parameters
    // both use the source fallback names.
    let mut duplicate = IndexMap::new();
    duplicate.insert("x".to_owned(), Arc::new(9_i64) as CoreIrValue);
    let duplicate_names =
        _non_static_arg_names(Some(&signature), &args[..2], &duplicate, &[], &[]).unwrap();
    assert_eq!(duplicate_names, vec!["args[0]", "args[1]", "kwargs['x']"]);
    let missing_names =
        _non_static_arg_names(Some(&signature), &args[..1], &IndexMap::new(), &[], &[]).unwrap();
    assert_eq!(missing_names, vec!["args[0]"]);

    // A positional-only name captured by **kwargs follows the literal source
    // post-binding ordering: the keyword entry is rendered as the parameter
    // name, not as kwargs['pos_only'].
    let positional_only = FunctionSignature::new(vec![
        ParameterSpec::new("pos_only", ParameterKind::PositionalOnly),
        ParameterSpec::new("kwargs", ParameterKind::VarKeyword),
    ]);
    let mut same_name = IndexMap::new();
    same_name.insert("pos_only".to_owned(), Arc::new(2_i64) as CoreIrValue);
    let same_name_names =
        _non_static_arg_names(Some(&positional_only), &args[..1], &same_name, &[], &[]).unwrap();
    assert_eq!(same_name_names, vec!["pos_only"]);

    // The source comprehension also omits a bound *args tuple when its
    // parameter name is present among the actual **kwargs keys.
    let variadic = FunctionSignature::new(vec![
        ParameterSpec::new("args", ParameterKind::VarPositional),
        ParameterSpec::new("kwargs", ParameterKind::VarKeyword),
    ]);
    let mut variadic_kwargs = IndexMap::new();
    variadic_kwargs.insert("args".to_owned(), Arc::new(2_i64) as CoreIrValue);
    let variadic_names =
        _non_static_arg_names(Some(&variadic), &args[..1], &variadic_kwargs, &[], &[]).unwrap();
    assert_eq!(variadic_names, vec!["args"]);

    let positional_default = FunctionSignature::new(vec![
        ParameterSpec::new("x", ParameterKind::PositionalOnly).with_default(true),
        ParameterSpec::new("rest", ParameterKind::VarKeyword),
    ]);
    let mut positional_as_keyword = IndexMap::new();
    positional_as_keyword.insert("x".to_owned(), Arc::new(2_i64) as CoreIrValue);
    let positional_default_names = _non_static_arg_names(
        Some(&positional_default),
        &[],
        &positional_as_keyword,
        &[],
        &[],
    )
    .unwrap();
    assert_eq!(positional_default_names, vec!["kwargs['x']"]);
}
