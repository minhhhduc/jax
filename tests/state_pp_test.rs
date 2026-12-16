//! Tests for ref-equation pretty printing (`jax/_src/state/primitives.py`).

use std::collections::HashMap;
use std::sync::Arc;

use num_bigint::BigInt;

use jax::_src::core::{
    AbstractValueRef, Atom, CoreIrValue, JaxprPpContext, PySliceSpec, ShapedArray, Var,
};
use jax::_src::dtypes::DType;
use jax::_src::pretty_printer::{OutputFormat, format_doc};
use jax::_src::state::indexing::{DimIndexerInput, IndexerValue, NDIndexer};
use jax::_src::state::primitives::{pp_addupdate_eqn, pp_get_eqn, pp_swap_eqn, pp_transforms};
use jax::_src::state::types::Transform;

fn render(doc: &jax::_src::pretty_printer::Doc) -> String {
    format_doc(doc, 80, false, OutputFormat::Text, false, "", None)
        .trim()
        .to_owned()
}

fn named_var(name: &str, shape: &[i64], context_names: &mut HashMap<usize, String>) -> Atom {
    let var = Var::from_abstract_value(AbstractValueRef::new(ShapedArray::new(
        shape.iter().map(|value| BigInt::from(*value)).collect(),
        DType::Float32,
        false,
    )));
    context_names.insert(var.allocation_id(), name.to_owned());
    Atom::Var(var)
}

fn indexer(shape: &[i64]) -> Arc<dyn Transform> {
    Arc::new(
        NDIndexer::from_indices_shape(
            &[
                DimIndexerInput::Value(IndexerValue::new(
                    Arc::new(BigInt::from(1)) as CoreIrValue,
                    Vec::new(),
                )),
                DimIndexerInput::Slice(PySliceSpec::new(
                    Some(BigInt::from(0)),
                    Some(BigInt::from(2)),
                    None,
                )),
            ],
            &shape
                .iter()
                .map(|value| BigInt::from(*value))
                .collect::<Vec<_>>(),
        )
        .unwrap(),
    )
}

#[test]
fn transforms_render_bracket_suffix_or_ellipsis() {
    let context = JaxprPpContext::new(None);
    assert_eq!(render(&pp_transforms(&context, &[])), "[...]");
    let indexer = indexer(&[4, 5]);
    assert_eq!(render(&pp_transforms(&context, &[indexer])), "[1,:2]");
}

#[test]
fn ref_equation_rules_render_source_forms() {
    let mut names = HashMap::new();
    let reference = named_var("x", &[4, 5], &mut names);
    let value = named_var("v", &[2], &mut names);
    let out = named_var("a", &[2], &mut names);
    let context = JaxprPpContext::new(Some(names));
    let transforms = [indexer(&[4, 5])];

    let get = pp_get_eqn(&context, &out, &reference, &transforms, false, None).unwrap();
    assert_eq!(render(&get), "a <- x[1,:2]");

    let swap = pp_swap_eqn(
        &context,
        &out,
        &reference,
        &value,
        &transforms,
        &Default::default(),
    )
    .unwrap();
    assert_eq!(render(&swap), "a, x[1,:2] <- x[1,:2], v");

    let set = pp_swap_eqn(
        &context,
        &out,
        &reference,
        &value,
        &transforms,
        &jax::_src::state::primitives::PpEqnStyle {
            out_is_ignored: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(render(&set), "x[1,:2] <- v");

    let addupdate = pp_addupdate_eqn(&context, &reference, &value, &transforms, None).unwrap();
    assert_eq!(render(&addupdate), "x[1,:2] += v");
}
