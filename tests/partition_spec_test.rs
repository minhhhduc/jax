use std::collections::BTreeSet;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use jax::_src::core::SourceErrorClass;
use jax::_src::partition_spec::{
    KindUpdate, Partition, PartitionInput, PartitionSpec, UnreducedKind, canonicalize_partition,
};

fn names(values: &[&str]) -> BTreeSet<String> {
    values.iter().map(|value| (*value).to_owned()).collect()
}

fn spec(
    partitions: Vec<PartitionInput>,
    unreduced: &[&str],
    reduced: &[&str],
    kind: Option<UnreducedKind>,
) -> Arc<PartitionSpec> {
    PartitionSpec::new(partitions, names(unreduced), names(reduced), kind).unwrap()
}

fn axis(name: &str) -> PartitionInput {
    PartitionInput::Axis(name.to_owned())
}

fn axes(values: &[&str]) -> PartitionInput {
    PartitionInput::Axes(values.iter().map(|value| (*value).to_owned()).collect())
}

#[test]
fn unreduced_kind_matches_source_enum_values_names_and_aliases() {
    let kinds = [
        (UnreducedKind::sum, 1, "sum"),
        (UnreducedKind::max, 2, "max"),
        (UnreducedKind::min, 3, "min"),
    ];
    for (kind, value, name) in kinds {
        assert_eq!(kind.value(), value);
        assert_eq!(kind.name(), name);
    }
    assert_eq!(UnreducedKind::sum, UnreducedKind::Sum);
    assert_eq!(UnreducedKind::max, UnreducedKind::Max);
    assert_eq!(UnreducedKind::min, UnreducedKind::Min);

    let hash = |kind: UnreducedKind| {
        let mut hasher = DefaultHasher::new();
        kind.hash(&mut hasher);
        hasher.finish()
    };
    assert_eq!(hash(UnreducedKind::sum), hash(UnreducedKind::Sum));
    assert_eq!(hash(UnreducedKind::max), hash(UnreducedKind::Max));
    assert_eq!(hash(UnreducedKind::min), hash(UnreducedKind::Min));
    assert_ne!(UnreducedKind::sum, UnreducedKind::max);
    assert_ne!(UnreducedKind::max, UnreducedKind::min);
    assert_ne!(UnreducedKind::sum, UnreducedKind::min);
}

#[test]
fn partitions_are_canonicalized_like_the_native_helper() {
    let empty = spec(Vec::new(), &[], &[], None);
    assert!(empty.partitions().is_empty());
    assert_eq!(empty.len(), 0);

    let single = spec(vec![axis("x")], &[], &[], None);
    assert_eq!(single.partitions(), &[Partition::Axis("x".to_owned())]);

    // A one-element tuple unwraps to its element, even when it is empty.
    let unwrapped = spec(vec![axes(&["x"])], &[], &[], None);
    assert_eq!(unwrapped.partitions(), &[Partition::Axis("x".to_owned())]);

    let pair = spec(vec![axes(&["x", "y"])], &[], &[], None);
    assert_eq!(
        pair.partitions(),
        &[Partition::Axes(vec!["x".to_owned(), "y".to_owned()])]
    );

    assert_eq!(
        spec(vec![PartitionInput::None], &[], &[], None).partitions(),
        &[Partition::None]
    );
    assert_eq!(
        spec(vec![axes(&[])], &[], &[], None).partitions(),
        &[Partition::None]
    );
    // A falsy top-level partition canonicalizes to None, exactly like `IsTrue`.
    assert_eq!(
        spec(vec![axis("")], &[], &[], None).partitions(),
        &[Partition::None]
    );
    assert_eq!(
        canonicalize_partition(PartitionInput::Unconstrained),
        Partition::Unconstrained
    );
    assert_eq!(
        canonicalize_partition(PartitionInput::None),
        Partition::None
    );
}

#[test]
fn equal_specs_share_one_interned_instance() {
    let first = spec(vec![axis("x")], &[], &[], None);
    let second = spec(vec![axis("x")], &[], &[], None);
    assert!(Arc::ptr_eq(&first, &second));

    let third = spec(vec![axis("y")], &[], &[], None);
    assert!(!Arc::ptr_eq(&first, &third));

    let with_unreduced = spec(vec![axis("x")], &["u"], &[], None);
    assert!(!Arc::ptr_eq(&first, &with_unreduced));
}

#[test]
fn repr_matches_the_source_format() {
    assert_eq!(spec(Vec::new(), &[], &[], None).repr(), "P()");
    assert_eq!(
        spec(vec![axis("x"), PartitionInput::None], &[], &[], None).repr(),
        "P('x', None)"
    );
    // The source slices `repr(partitions)[1:-1]`, so a one-entry canonical
    // tuple keeps its trailing comma.
    assert_eq!(spec(vec![axis("x")], &[], &[], None).repr(), "P('x',)");
    assert_eq!(
        spec(vec![axes(&["x", "y"])], &[], &[], None).repr(),
        "P(('x', 'y'),)"
    );
    assert_eq!(
        spec(vec![PartitionInput::Unconstrained], &[], &[], None).repr(),
        "P(UNCONSTRAINED,)"
    );
    assert_eq!(
        spec(vec![axis("x")], &["u"], &[], None).repr(),
        "P('x', unreduced={'u'}, unreduced_kind=sum)"
    );
    // `_check` rejects an `unreduced_kind` without unreduced axes, so a
    // reduced-only spec carries no kind.
    assert_eq!(
        spec(vec![axis("x")], &[], &["r"], None).repr(),
        "P('x', reduced={'r'})"
    );
    assert_eq!(
        spec(vec![axis("x")], &["u"], &["r"], Some(UnreducedKind::Min)).repr(),
        "P('x', unreduced={'u'}, reduced={'r'}, unreduced_kind=min)"
    );
}

#[test]
fn unreduced_metadata_is_validated() {
    let err = PartitionSpec::new(
        vec![axis("x")],
        names(&["a"]),
        names(&["a"]),
        Some(UnreducedKind::Sum),
    )
    .unwrap_err();
    assert_eq!(err.class(), SourceErrorClass::ValueError);
    assert!(err.message().contains("cannot overlap"));

    let err = PartitionSpec::new(
        vec![axis("x")],
        BTreeSet::new(),
        names(&["r"]),
        Some(UnreducedKind::Sum),
    )
    .unwrap_err();
    assert_eq!(err.class(), SourceErrorClass::ValueError);
    assert!(
        err.message()
            .contains("should be `None` when `unreduced` is an empty set")
    );

    let err = PartitionSpec::new(
        vec![axis("u"), axis("x")],
        names(&["u"]),
        BTreeSet::new(),
        Some(UnreducedKind::Sum),
    )
    .unwrap_err();
    assert_eq!(err.class(), SourceErrorClass::ValueError);
    assert!(
        err.message()
            .contains("partitions cannot overlap with unreduced axes")
    );
    // The message names the whole canonical partitions sequence.
    assert!(
        err.message().contains("Got partitions: ('u', 'x')"),
        "{}",
        err.message()
    );

    let err =
        PartitionSpec::new(vec![axes(&["r"])], BTreeSet::new(), names(&["r"]), None).unwrap_err();
    assert_eq!(err.class(), SourceErrorClass::ValueError);
    assert!(
        err.message()
            .contains("partitions cannot overlap with reduced axes")
    );

    // An empty `unreduced` keeps an explicit kind rejected, but the default
    // kind is inferred only when the set is non-empty.
    let inferred = spec(vec![axis("x")], &["u"], &[], None);
    assert_eq!(inferred.unreduced_kind(), Some(UnreducedKind::Sum));
}

#[test]
fn unconstrained_sentinel_and_constructor_arguments() {
    let unconstrained = PartitionSpec::new(
        vec![PartitionSpec::unconstrained()],
        BTreeSet::new(),
        BTreeSet::new(),
        None,
    )
    .unwrap();
    assert_eq!(unconstrained.partitions(), &[Partition::Unconstrained]);
    assert_eq!(unconstrained.repr(), "P(UNCONSTRAINED,)");

    let spec = spec(vec![axis("x")], &["u"], &[], None);
    let (partitions, unreduced, reduced, kind) = spec.new_args_ex();
    assert_eq!(partitions, vec![Partition::Axis("x".to_owned())]);
    assert_eq!(unreduced, names(&["u"]));
    assert!(reduced.is_empty());
    assert_eq!(kind, Some(UnreducedKind::Sum));
}

#[test]
fn adding_specs_and_axis_names_follows_the_source_branches() {
    let left = spec(vec![axis("x")], &[], &[], None);
    let right = spec(vec![axis("y")], &[], &[], None);
    let combined = left.add_spec(&right).unwrap();
    assert_eq!(
        combined.partitions(),
        &[
            Partition::Axis("x".to_owned()),
            Partition::Axis("y".to_owned())
        ]
    );
    assert!(combined.unreduced().is_empty());

    // Different unreduced kinds cannot be added.
    let summed = spec(vec![axis("x")], &["u"], &[], None);
    let maxed = partition_spec_kind(vec![axis("x")], &["u"], &[], UnreducedKind::Max);
    let err = summed.add_spec(&maxed).unwrap_err();
    assert_eq!(err.class(), SourceErrorClass::TypeError);
    assert!(err.message().contains("unreduced_kind differs"));

    // Tuple addition on both sides, including the unreduced guard.
    let appended = left.add_axis_names(&["z".to_owned()], false).unwrap();
    assert_eq!(appended.partitions().len(), 2);
    let prepended = left.add_axis_names(&["w".to_owned()], true).unwrap();
    assert_eq!(
        prepended.partitions(),
        &[
            Partition::Axis("w".to_owned()),
            Partition::Axis("x".to_owned())
        ]
    );

    let err = summed.add_axis_names(&["z".to_owned()], false).unwrap_err();
    assert_eq!(err.class(), SourceErrorClass::TypeError);
    assert!(err.message().contains("`__add__` of PartitionSpec"));
    let err = summed.add_axis_names(&["z".to_owned()], true).unwrap_err();
    assert!(err.message().contains("`__radd__` of PartitionSpec"));
}

fn partition_spec_kind(
    partitions: Vec<PartitionInput>,
    unreduced: &[&str],
    reduced: &[&str],
    kind: UnreducedKind,
) -> Arc<PartitionSpec> {
    spec(partitions, unreduced, reduced, Some(kind))
}

#[test]
fn indexing_requires_a_plain_spec() {
    let plain = spec(vec![axis("x"), PartitionInput::None], &[], &[], None);
    assert_eq!(plain.len(), 2);
    assert_eq!(
        plain.get(0).unwrap(),
        Some(&Partition::Axis("x".to_owned()))
    );
    assert_eq!(plain.get(9).unwrap(), None);
    assert_eq!(plain.iter().unwrap().count(), 2);

    let with_unreduced = spec(vec![axis("x")], &["u"], &[], None);
    let err = with_unreduced.get(0).unwrap_err();
    assert_eq!(err.class(), SourceErrorClass::ValueError);
    assert!(err.message().contains("Using pspec[...] is dangerous"));
    assert!(with_unreduced.iter().is_err());
}

#[test]
fn index_and_count_canonicalize_the_probe() {
    let repeated = spec(vec![axis("x"), axis("x"), axes(&["y"])], &[], &[], None);
    assert_eq!(repeated.index(axes(&["x"])).unwrap(), 0);
    assert_eq!(repeated.index(axis("y")).unwrap(), 2);
    assert_eq!(repeated.count(axes(&["x"])), 2);
    assert_eq!(repeated.count(PartitionInput::None), 0);
    let err = repeated.index(axis("missing")).unwrap_err();
    assert_eq!(err.class(), SourceErrorClass::ValueError);
    assert_eq!(err.message(), "tuple.index(x): x not in tuple");
}

#[test]
fn update_keeps_unspecified_fields_and_can_clear_the_kind() {
    let original = spec(
        vec![axes(&["x", "y"])],
        &["u"],
        &["r"],
        Some(UnreducedKind::Min),
    );
    let widened = original
        .update(
            Some(vec![PartitionInput::None, PartitionInput::None]),
            None,
            None,
            KindUpdate::Keep,
        )
        .unwrap();
    assert_eq!(widened.partitions().len(), 2);
    assert_eq!(widened.unreduced(), original.unreduced());
    assert_eq!(widened.unreduced_kind(), Some(UnreducedKind::Min));

    let cleared = original
        .update(
            None,
            Some(BTreeSet::new()),
            Some(BTreeSet::new()),
            KindUpdate::Set(None),
        )
        .unwrap();
    assert_eq!(cleared.unreduced_kind(), None);
    assert!(cleared.unreduced().is_empty());
    assert!(cleared.reduced().is_empty());

    // The invalid combination is rejected by the same validation as `P(...)`.
    assert_eq!(
        original
            .update(None, Some(BTreeSet::new()), None, KindUpdate::Keep)
            .unwrap_err()
            .class(),
        SourceErrorClass::ValueError
    );
}

#[test]
fn conversion_helpers_keep_identity_and_swap_accumulation_sets() {
    let original = spec(vec![axis("x")], &[], &["r"], None);
    let lo = original.to_lo();
    assert_eq!(lo.len(), 1);
    assert!(Arc::ptr_eq(&lo[0], &original));
    assert!(Arc::ptr_eq(&original.to_tangent_spec(), &original));

    let ct = original.to_ct_spec().unwrap();
    assert_eq!(ct.unreduced(), &names(&["r"]));
    assert!(ct.reduced().is_empty());
    assert_eq!(ct.unreduced_kind(), Some(UnreducedKind::Sum));

    // A spec with an unreduced set transposes back to an empty unreduced set.
    let back = ct.to_ct_spec().unwrap();
    assert!(back.unreduced().is_empty());
    assert_eq!(back.reduced(), &names(&["r"]));
    assert_eq!(back.unreduced_kind(), None);

    let non_sum = partition_spec_kind(vec![axis("x")], &["u"], &[], UnreducedKind::Max);
    assert_eq!(
        non_sum.to_ct_spec().unwrap_err().class(),
        SourceErrorClass::AssertionError
    );
}

#[test]
fn normalized_specs_replace_unconstrained_entries_and_pad() {
    let original = spec(
        vec![PartitionInput::Unconstrained, axis("x")],
        &[],
        &[],
        None,
    );
    let normalized = original.normalized_spec_for_aval(4).unwrap();
    assert_eq!(
        normalized.partitions(),
        &[
            Partition::None,
            Partition::Axis("x".to_owned()),
            Partition::None,
            Partition::None
        ]
    );

    // Ranks below the partition count are rejected; equal/greater ranks pass.
    assert!(original.check_compatible_wrt_shape(&[2, 3]).is_ok());
    assert_eq!(
        original
            .check_compatible_wrt_shape(&[2])
            .unwrap_err()
            .class(),
        SourceErrorClass::ValueError
    );
}

#[test]
fn shape_compatibility_reports_rank_errors() {
    let two = spec(vec![axis("x"), axis("y")], &[], &[], None);
    assert!(two.check_compatible_wrt_shape(&[2, 3, 4]).is_ok());
    let err = two.check_compatible_wrt_shape(&[2]).unwrap_err();
    assert_eq!(err.class(), SourceErrorClass::ValueError);
    assert_eq!(
        err.message(),
        "PartitionSpec P('x', 'y') is only valid for values of rank at least 2, but was \
         applied to a value of rank 1."
    );

    let scalar = two.check_compatible_wrt_shape(&[]).unwrap_err();
    assert!(
        scalar
            .message()
            .ends_with("rank 0. For scalars the PartitionSpec should be P()")
    );
}
