use std::sync::Arc;

use jax::_src::core::{CoreIrValue, SourceErrorClass};
use jax::_src::dtypes::DType;
use jax::_src::reduction_order::{
    Cast, Intrinsic, NamedEnum, Order, OrderInput, Pad, PadModeInput, PadVal, ReductionOrder, Ring,
    RingDir, RingDirectionInput, Split, SplitInput, Tile, Unordered, get_intrinsic, is_leaf_order,
    normalize_order, register_intrinsic, xlane,
};

fn linear() -> OrderInput {
    OrderInput::Name("linear".to_owned())
}

fn name(value: &str) -> OrderInput {
    OrderInput::Name(value.to_owned())
}

#[test]
fn enum_names_match_the_source_members() {
    assert_eq!(ReductionOrder::Unordered.name(), "unordered");
    assert_eq!(ReductionOrder::Linear.name(), "linear");
    assert_eq!(ReductionOrder::Unreduced.name(), "unreduced");
    assert_eq!(Split::Block.name(), "block");
    assert_eq!(Split::Strided.name(), "strided");
    assert_eq!(PadVal::Zero.name(), "zero");
    assert_eq!(PadVal::Absent.name(), "absent");
    assert_eq!(RingDir::Asc.name(), "asc");
    assert_eq!(RingDir::Desc.name(), "desc");
    assert_eq!(RingDir::Bidir.name(), "bidir");
}

#[test]
fn leaf_values_validate_their_fields() {
    assert_eq!(Intrinsic::new("allreduce").unwrap().name, "allreduce");
    let err = Intrinsic::new("").unwrap_err();
    assert_eq!(err.class(), SourceErrorClass::ValueError);
    assert_eq!(
        err.message(),
        "Intrinsic.name must be a non-empty str, got ''"
    );

    assert_eq!(Unordered::new(None).unwrap().scope, None);
    assert_eq!(
        Unordered::new(Some("x".to_owned()))
            .unwrap()
            .scope
            .as_deref(),
        Some("x")
    );
    let err = Unordered::new(Some(String::new())).unwrap_err();
    assert_eq!(
        err.message(),
        "Unordered.scope must be None or non-empty str, got ''"
    );
}

#[test]
fn normalize_order_accepts_names_and_rejects_unknown_values() {
    assert_eq!(
        normalize_order(name("unordered")).unwrap(),
        Order::Reduction(ReductionOrder::Unordered)
    );
    assert_eq!(
        normalize_order(name("unreduced")).unwrap(),
        Order::Reduction(ReductionOrder::Unreduced)
    );
    assert_eq!(
        normalize_order(OrderInput::Order(Order::None)).unwrap(),
        Order::None
    );

    let err = normalize_order(name("bogus")).unwrap_err();
    assert_eq!(err.class(), SourceErrorClass::ValueError);
    assert_eq!(err.message(), "Invalid reduction order: 'bogus'");
}

#[test]
fn tile_coerces_string_fields_and_nested_orders() {
    let tile = Tile::new(
        4,
        name("unordered"),
        linear(),
        SplitInput::Name("lanes".to_owned()),
        PadModeInput::Name("absent".to_owned()),
    )
    .unwrap();
    assert_eq!(tile.tile, 4);
    assert_eq!(tile.inner, Order::Reduction(ReductionOrder::Unordered));
    assert_eq!(tile.outer, Order::Reduction(ReductionOrder::Linear));
    // `lanes` is the source alias for the strided split.
    assert_eq!(tile.split, Split::Strided);
    assert_eq!(tile.pad, Some(PadVal::Absent));

    let no_pad = Tile::new(
        2,
        linear(),
        linear(),
        SplitInput::Value(Split::Block),
        PadModeInput::None,
    )
    .unwrap();
    assert_eq!(no_pad.pad, None);

    let err = Tile::new(
        2,
        linear(),
        linear(),
        SplitInput::Name("diagonal".to_owned()),
        PadModeInput::None,
    )
    .unwrap_err();
    assert_eq!(err.message(), "Invalid split='diagonal'.");

    let err = Tile::new(
        2,
        linear(),
        linear(),
        SplitInput::Value(Split::Block),
        PadModeInput::Name("sample".to_owned()),
    )
    .unwrap_err();
    assert_eq!(err.message(), "Invalid pad='sample'.");
}

#[test]
fn pad_cast_and_ring_validate_their_fields() {
    let pad = Pad::new(8, linear(), PadModeInput::Value(PadVal::Zero)).unwrap();
    assert_eq!(pad.multiple, 8);
    assert_eq!(pad.pad, PadVal::Zero);
    assert_eq!(
        Pad::new(8, linear(), PadModeInput::None)
            .unwrap_err()
            .message(),
        "Invalid pad=None."
    );

    let cast = Cast::new(DType::Float32, name("unordered")).unwrap();
    assert_eq!(cast.dtype, DType::Float32);
    assert_eq!(cast.order, Order::Reduction(ReductionOrder::Unordered));

    let ring = Ring::new(RingDirectionInput::Name("bidi".to_owned()), Some(1)).unwrap();
    assert_eq!(ring.direction, RingDir::Bidir);
    assert_eq!(ring.split_axis, Some(1));
    let err = Ring::new(RingDirectionInput::Name("spiral".to_owned()), None).unwrap_err();
    assert_eq!(err.message(), "Invalid direction='spiral'.");
}

#[test]
fn tile_validates_split_before_nested_orders() {
    // Source `Tile.__post_init__` validates split first, then pad, then the
    // nested inner/outer orders.
    let err = Tile::new(
        2,
        name("bogus_inner"),
        linear(),
        SplitInput::Name("bogus_split".to_owned()),
        PadModeInput::None,
    )
    .unwrap_err();
    assert_eq!(err.message(), "Invalid split='bogus_split'.");

    let err = Tile::new(
        2,
        name("bogus_inner"),
        linear(),
        SplitInput::Value(Split::Block),
        PadModeInput::Name("bogus_pad".to_owned()),
    )
    .unwrap_err();
    assert_eq!(err.message(), "Invalid pad='bogus_pad'.");

    let err = Tile::new(
        2,
        name("bogus_inner"),
        linear(),
        SplitInput::Value(Split::Block),
        PadModeInput::None,
    )
    .unwrap_err();
    assert_eq!(err.message(), "Invalid reduction order: 'bogus_inner'");
}

#[test]
fn leaf_order_classification_matches_the_source() {
    assert!(is_leaf_order(&Order::None));
    assert!(is_leaf_order(&Order::Reduction(ReductionOrder::Linear)));
    assert!(is_leaf_order(&Order::Reduction(ReductionOrder::Unordered)));
    assert!(is_leaf_order(&Order::Intrinsic(
        Intrinsic::new("reduce").unwrap()
    )));
    assert!(is_leaf_order(&Order::Unordered(
        Unordered::new(None).unwrap()
    )));
    assert!(!is_leaf_order(&Order::Reduction(ReductionOrder::Unreduced)));
    assert!(!is_leaf_order(&Order::Tile(Box::new(
        Tile::new(
            2,
            linear(),
            linear(),
            SplitInput::Value(Split::Block),
            PadModeInput::None,
        )
        .unwrap()
    ))));
}

#[test]
fn xlane_builds_a_strided_tile() {
    let lane = xlane(name("unordered"), linear(), 128, PadModeInput::None).unwrap();
    assert_eq!(lane.tile, 128);
    assert_eq!(lane.split, Split::Strided);
    assert_eq!(lane.inner, Order::Reduction(ReductionOrder::Unordered));
    assert_eq!(lane.outer, Order::Reduction(ReductionOrder::Linear));
    assert_eq!(lane.pad, None);
}

#[test]
fn intrinsics_register_after_name_validation() {
    let called = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let counter = Arc::clone(&called);
    register_intrinsic(
        "test_passthrough",
        Arc::new(move |args: &[CoreIrValue]| {
            counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(Arc::clone(&args[0]))
        }),
    )
    .unwrap();

    let imp = get_intrinsic("test_passthrough").expect("registered intrinsic");
    let value: CoreIrValue = Arc::new(3_i64);
    let out = imp(std::slice::from_ref(&value)).unwrap();
    assert!(Arc::ptr_eq(&out, &value));
    assert_eq!(called.load(std::sync::atomic::Ordering::SeqCst), 1);

    assert!(register_intrinsic("", Arc::new(|_| unreachable!())).is_err());
    assert!(get_intrinsic("missing_intrinsic").is_none());
}

#[test]
fn reduction_order_contract_surface_preserves_aliases() {
    let lane = xlane(name("linear"), name("unordered"), 128, PadModeInput::None).unwrap();
    assert_eq!(lane.split, Split::Strided);
    assert_eq!(lane.pad, None);
    assert!(is_leaf_order(&Order::Reduction(ReductionOrder::Linear)));
}

#[test]
fn lax_reduction_order_namespace_reexports_the_core_contract() {
    let order = jax::_src::lax::_reduction_order::normalize_order(name("linear")).unwrap();
    assert_eq!(order, Order::Reduction(ReductionOrder::Linear));
}
