use std::sync::Arc;

use jax::_src::core::CoreIrValue;
use jax::_src::flattree::{
    Either, FlatTree, flatten_list, nones, pack_dict, pack_tuple, statics_mask, treedef_args_to_ft,
    treedef_to_ft, zipstar,
};
use jax::_src::tree_util::{PyTreeValue, tracing_registry, treedef_tuple_tracing_registry};

#[test]
fn flattree_adt_operations_and_filter_roundtrip() {
    let left: Either<i32, &str> = Either::left(10);
    assert!(left.is_left());
    assert_eq!(left.from_left().unwrap(), 10);
    let right: Either<i32, &str> = Either::right("ok");
    assert!(right.is_right());
    assert_eq!(right.from_right().unwrap(), "ok");

    let list_ft = flatten_list([1_i32, 2, 3]);
    assert_eq!(list_ft.len(), 3);
    assert!(list_ft.unpackable());

    let mapped = list_ft.clone().map(|x| x * 10);
    assert_eq!(mapped.vals(), vec![&10, &20, &30]);

    let sum_ft = mapped.clone().map2([1_i32, 2, 3], |a, b| a + b).unwrap();
    assert_eq!(sum_ft.vals(), vec![&11, &22, &33]);

    let trip_ft = sum_ft
        .map3([1_i32, 1, 1], [2_i32, 2, 2], |a, b, c| a + b + c)
        .unwrap();
    assert_eq!(trip_ft.vals(), vec![&14, &25, &36]);

    let (u1, u2) = trip_ft.enumerate().unzip2();
    assert_eq!(u1.vals(), vec![&0, &1, &2]);
    assert_eq!(u2.vals(), vec![&14, &25, &36]);

    let filtered = u2.filter(|v| *v > 20).unwrap();
    assert_eq!(filtered.len(), 2);
    assert_eq!(filtered.vals(), vec![&25, &36]);
    let unfiltered = filtered.unfilter().unwrap();
    assert_eq!(unfiltered.len(), 3);
    let recovered: Vec<i32> = unfiltered
        .into_vals()
        .into_iter()
        .map(|v| *v.downcast_ref::<i32>().unwrap())
        .collect();
    assert_eq!(recovered, vec![14, 25, 36]);

    let aux: CoreIrValue = Arc::new("aux_meta".to_owned());
    let with_aux = list_ft.with_aux(Arc::clone(&aux));
    assert_eq!(with_aux.len(), 3);
    let (main, got_aux) = with_aux.unpack_aux().unwrap();
    assert_eq!(main.len(), 3);
    assert!(Arc::ptr_eq(&got_aux, &aux));

    let d = pack_dict(vec![
        ("b".to_owned(), FlatTree::singleton(2_i32)),
        ("a".to_owned(), FlatTree::singleton(1_i32)),
    ]);
    assert_eq!(d.vals(), vec![&1, &2]);

    let row1 = flatten_list([1_i32, 2]);
    let row2 = flatten_list([3_i32, 4]);
    let zipped = zipstar(pack_tuple(vec![row1, row2])).unwrap();
    let cols = zipped.unpack().unwrap();
    assert_eq!(cols.len(), 2);
    assert_eq!(cols[0].vals(), vec![&1, &3]);
    assert_eq!(cols[1].vals(), vec![&2, &4]);
}

#[test]
fn flattree_treedef_statics_mask_and_macros() {
    let reg = tracing_registry();
    let leaf: PyTreeValue = Arc::new(1_i32);
    let (_, leaf_td) = reg.flatten(&leaf, None).unwrap();
    let pair_td = treedef_tuple_tracing_registry(&[leaf_td.clone(), leaf_td]);
    let args_td = treedef_tuple_tracing_registry(&[pair_td]);

    let empty = treedef_to_ft(args_td.clone());
    assert_eq!(empty.len(), 2);
    let populated = treedef_args_to_ft(&args_td, vec![100_i32, 200]).unwrap();
    let unpacked_args = populated.unpack().unwrap();
    assert_eq!(unpacked_args.len(), 1);
    assert!(unpacked_args[0].unpackable());
    let inner_leaves = unpacked_args[0].clone().unpack().unwrap();
    assert_eq!(inner_leaves.len(), 2);

    assert_eq!(nones(3).len(), 3);
    assert_eq!(jax::macros::_src::flattree::nones!(2).len(), 2);

    let mask = jax::macros::_src::flattree::statics_mask!(
        3,
        &["k1".to_owned(), "k2".to_owned()],
        &[-1],
        &["k2".to_owned()],
    )
    .unwrap();
    assert_eq!(
        mask,
        statics_mask(
            3,
            &["k1".to_owned(), "k2".to_owned()],
            &[-1],
            &["k2".to_owned()],
        )
        .unwrap()
    );
    assert_eq!(mask, vec![false, false, true, false, true]);

    let m_list = jax::macros::_src::flattree::flatten_list!([5_i32, 6]);
    let m_dict = jax::macros::_src::flattree::pack_dict!(vec![("z".to_owned(), m_list),]);
    let m_tup = jax::macros::_src::flattree::pack_tuple!(vec![m_dict]);
    assert_eq!(m_tup.vals(), vec![&5, &6]);
    assert_eq!(
        jax::macros::_src::flattree::treedef_to_ft!(args_td).len(),
        2
    );
}
