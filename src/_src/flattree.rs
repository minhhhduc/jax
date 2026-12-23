//! Source `jax._src.flattree`: the `FlatTree` functor over flattened RustTrees,
//! tuples, dicts, singletons, statics and filtered trees.
//!
//! Leaves are [`CoreIrValue`]s, the port's universal value representation.
//! Statics use [`WrapHashably`] so equality/hashing keep the source "hash the
//! value when possible, otherwise compare identity" rule. Filtered trees keep
//! the filtered-out values inside `Either` leaves (source `FTFiltered`); `map`
//! only rewrites kept (right) values.
//!
//! `FlatTree` equality, hashing and `__repr__` follow the source case
//! semantics with one boundary: opaque host values compare by handle identity
//! and render as `<value>`, because the port has no universal value `repr`.

use std::any::Any;
use std::collections::BTreeMap;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use indexmap::IndexMap;

use super::api_util::WrapHashably;
use super::core::{CoreIrValue, SourceError, SourceErrorClass};
use super::tree_util::{
    KeyEntry, RustTreeAuxValue, RustTreeDef, RustTreeDict, RustTreeNodeKind, RustTreeRegistry, RustTreeTuple,
    rusttree_none, tracing_registry, treedef_children, treedef_tuple_tracing_registry,
};
use super::util::{self, Either};

/// Source `FlatTree a`.
#[derive(Clone, Debug)]
pub enum FlatTree {
    /// Source `FTTuple`.
    Tuple(Vec<FlatTree>),
    /// Source `FTDict`; keys are sorted.
    Dict {
        keys: Vec<String>,
        vals: Vec<FlatTree>,
    },
    /// Source `FTPyTree`: flat leaves plus their `RustTreeDef`.
    RustTree {
        xs: Vec<CoreIrValue>,
        treedef: RustTreeDef,
    },
    /// Source `FTSingleton`.
    Singleton(CoreIrValue),
    /// Source `FTStatic`: an auxiliary value with no leaves.
    Static(WrapHashably),
    /// Source `FTFiltered`: leaves are `Either<CoreIrValue>`, kept on the right.
    Filtered(Box<FlatTree>),
}

/// Source `pack` inputs: nested tuples/dicts of `FlatTree`s.
pub enum PackInput {
    Tree(FlatTree),
    Tuple(Vec<PackInput>),
    Dict(Vec<(String, PackInput)>),
}

impl From<FlatTree> for PackInput {
    fn from(tree: FlatTree) -> Self {
        Self::Tree(tree)
    }
}

fn downcast_either(value: &CoreIrValue) -> Result<&Either<CoreIrValue>, SourceError> {
    (&**value as &dyn Any)
        .downcast_ref::<Either<CoreIrValue>>()
        .ok_or_else(|| {
            SourceError::new(
                SourceErrorClass::TypeError,
                "filtered FlatTree leaf is not an Either",
            )
        })
}

impl FlatTree {
    /// Source `len`.
    pub fn len(&self) -> Result<usize, SourceError> {
        match self {
            Self::Tuple(elts) => elts.iter().try_fold(0usize, |n, e| Ok(n + e.len()?)),
            Self::Dict { vals, .. } => vals.iter().try_fold(0usize, |n, v| Ok(n + v.len()?)),
            Self::RustTree { xs, .. } => Ok(xs.len()),
            Self::Singleton(_) => Ok(1),
            Self::Static(_) => Ok(0),
            Self::Filtered(inner) => {
                let mut kept = 0;
                for leaf in inner.vals()? {
                    if downcast_either(&leaf)?.is_right() {
                        kept += 1;
                    }
                }
                Ok(kept)
            }
        }
    }

    pub fn is_empty(&self) -> Result<bool, SourceError> {
        Ok(self.len()? == 0)
    }

    /// Source `tree`; `FTSingleton`/`FTFiltered` have no such property.
    pub fn tree(&self) -> Result<RustTreeDef, SourceError> {
        match self {
            Self::RustTree { treedef, .. } => Ok(treedef.clone()),
            Self::Tuple(elts) => {
                let children = elts.iter().map(Self::tree).collect::<Result<Vec<_>, _>>()?;
                Ok(treedef_tuple_tracing_registry(&children))
            }
            Self::Dict { .. } => {
                // Source roundtrips through values: there is no dict analog of
                // `treedef_tuple`.
                let zeros = vec![Arc::new(0_i64) as CoreIrValue; self.len()?];
                let object = self.update(&zeros)?.unflatten()?;
                Ok(tracing_registry().flatten(&object, None)?.1)
            }
            Self::Static(_) => Ok(tracing_registry()
                .flatten(&(Arc::new(0_i64) as CoreIrValue), None)?
                .1),
            Self::Singleton(_) | Self::Filtered(_) => Err(SourceError::new(
                SourceErrorClass::AttributeError,
                "'FlatTree' object has no attribute 'tree'",
            )),
        }
    }

    /// Source `map`: rewrite every kept leaf.
    pub fn map<F>(&self, f: &mut F) -> Result<FlatTree, SourceError>
    where
        F: FnMut(CoreIrValue) -> Result<CoreIrValue, SourceError>,
    {
        self.map_dyn(f)
    }

    /// Erased `map` body: the filtered case recurses with a wrapper closure, so
    /// the recursion must not be monomorphised on a fresh closure type.
    fn map_dyn(
        &self,
        f: &mut dyn FnMut(CoreIrValue) -> Result<CoreIrValue, SourceError>,
    ) -> Result<FlatTree, SourceError> {
        match self {
            Self::Tuple(elts) => Ok(Self::Tuple(
                elts.iter()
                    .map(|e| e.map_dyn(f))
                    .collect::<Result<Vec<_>, _>>()?,
            )),
            Self::Dict { keys, vals } => Ok(Self::Dict {
                keys: keys.clone(),
                vals: vals
                    .iter()
                    .map(|v| v.map_dyn(f))
                    .collect::<Result<Vec<_>, _>>()?,
            }),
            Self::RustTree { xs, treedef } => Ok(Self::RustTree {
                xs: xs
                    .iter()
                    .map(|x| f(Arc::clone(x)))
                    .collect::<Result<Vec<_>, _>>()?,
                treedef: treedef.clone(),
            }),
            Self::Singleton(val) => Ok(Self::Singleton(f(Arc::clone(val))?)),
            Self::Static(_) => Ok(self.clone()),
            Self::Filtered(inner) => {
                let mut keep_or_map = |leaf: CoreIrValue| {
                    let either = downcast_either(&leaf)?;
                    if either.is_right() {
                        Ok(Arc::new(Either::right(f(Arc::clone(either.val()))?)) as CoreIrValue)
                    } else {
                        Ok(Arc::new(either.clone()) as CoreIrValue)
                    }
                };
                let mapped = inner.map_dyn(&mut keep_or_map)?;
                Ok(Self::Filtered(Box::new(mapped)))
            }
        }
    }

    /// Source `map2`: pair every leaf with one entry of `ys`.
    pub fn map2<F>(&self, ys: &[CoreIrValue], f: &mut F) -> Result<FlatTree, SourceError>
    where
        F: FnMut(CoreIrValue, CoreIrValue) -> Result<CoreIrValue, SourceError>,
    {
        let n = self.len()?;
        if ys.len() != n {
            return Err(SourceError::new(
                SourceErrorClass::AssertionError,
                format!("map2 expected {n} values, got {}", ys.len()),
            ));
        }
        let mut iter = ys.iter();
        self.map(&mut |x| {
            let y = iter.next().expect("length checked");
            f(x, Arc::clone(y))
        })
    }

    /// Source `map3`: pair every leaf with one entry of `ys` and `zs`.
    pub fn map3<F>(
        &self,
        ys: &[CoreIrValue],
        zs: &[CoreIrValue],
        f: &mut F,
    ) -> Result<FlatTree, SourceError>
    where
        F: FnMut(CoreIrValue, CoreIrValue, CoreIrValue) -> Result<CoreIrValue, SourceError>,
    {
        let n = self.len()?;
        if ys.len() != n || zs.len() != n {
            return Err(SourceError::new(
                SourceErrorClass::AssertionError,
                format!(
                    "map3 expected {n} values, got {} and {}",
                    ys.len(),
                    zs.len()
                ),
            ));
        }
        let mut ys_iter = ys.iter();
        let mut zs_iter = zs.iter();
        self.map(&mut |x| {
            let y = ys_iter.next().expect("length checked");
            let z = zs_iter.next().expect("length checked");
            f(x, Arc::clone(y), Arc::clone(z))
        })
    }

    /// Source `void`.
    pub fn void(&self) -> Result<FlatTree, SourceError> {
        self.map(&mut |_| Ok(rusttree_none()))
    }

    /// Source `unzip2`: split each 2-tuple leaf into two trees.
    pub fn unzip2(&self) -> Result<(FlatTree, FlatTree), SourceError> {
        let mut ys = Vec::new();
        let mut zs = Vec::new();
        for leaf in self.vals()? {
            let pair = (&*leaf as &dyn Any)
                .downcast_ref::<RustTreeTuple>()
                .ok_or_else(|| {
                    SourceError::new(SourceErrorClass::TypeError, "unzip2 leaf is not a 2-tuple")
                })?;
            if pair.0.len() != 2 {
                return Err(SourceError::new(
                    SourceErrorClass::ValueError,
                    "not enough values to unpack (expected 2)",
                ));
            }
            ys.push(Arc::clone(&pair.0[0]));
            zs.push(Arc::clone(&pair.0[1]));
        }
        Ok((self.update(&ys)?, self.update(&zs)?))
    }

    /// Source `unpackable`: whether `unpack` applies to this tree.
    pub fn unpackable(&self) -> bool {
        match self {
            Self::Tuple(_) => true,
            Self::RustTree { treedef, .. } => matches!(
                treedef.node_data().map(|(kind, _)| kind),
                Some(RustTreeNodeKind::Tuple | RustTreeNodeKind::List)
            ),
            _ => false,
        }
    }

    /// Source `unpack`: split a tuple-shaped tree into its components.
    pub fn unpack(&self) -> Result<Vec<FlatTree>, SourceError> {
        match self {
            Self::Tuple(elts) => Ok(elts.clone()),
            Self::RustTree { xs, treedef } => {
                let treedefs = treedef_children(treedef);
                let sizes: Vec<usize> = treedefs.iter().map(RustTreeDef::num_leaves).collect();
                let parts = util::split_list_checked(xs, &sizes).map_err(|error| {
                    SourceError::new(SourceErrorClass::ValueError, error.to_string())
                })?;
                Ok(treedefs
                    .into_iter()
                    .zip(parts)
                    .map(|(treedef, xs)| Self::RustTree { xs, treedef })
                    .collect())
            }
            Self::Filtered(inner) => Ok(inner
                .unpack()?
                .into_iter()
                .map(|tree| Self::Filtered(Box::new(tree)))
                .collect()),
            _ => Err(SourceError::new(
                SourceErrorClass::TypeError,
                "Not a FlatTree tuple",
            )),
        }
    }

    /// Source `unpack2`: unpack the tree and each of its components.
    pub fn unpack2(&self) -> Result<Vec<Vec<FlatTree>>, SourceError> {
        self.unpack()?.iter().map(FlatTree::unpack).collect()
    }

    /// Source `with_aux`: append a static auxiliary leaf.
    pub fn with_aux(&self, aux: CoreIrValue) -> FlatTree {
        Self::Tuple(vec![
            self.clone(),
            Self::Static(WrapHashably::from_core_value(aux)),
        ])
    }

    /// Source `unpack_aux`: split a `(tree, static)` pair.
    pub fn unpack_aux(&self) -> Result<(FlatTree, CoreIrValue), SourceError> {
        let parts = self.unpack()?;
        if parts.len() != 2 {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                format!("expected 2 values to unpack, got {}", parts.len()),
            ));
        }
        match &parts[1] {
            Self::Static(static_value) => Ok((parts[0].clone(), Arc::clone(&static_value.val))),
            _ => Err(SourceError::new(
                SourceErrorClass::AssertionError,
                "expected an FTStatic auxiliary",
            )),
        }
    }

    /// Source `unflatten`.
    pub fn unflatten(&self) -> Result<CoreIrValue, SourceError> {
        match self {
            Self::RustTree { xs, treedef } => treedef.unflatten(xs.clone()),
            Self::Tuple(elts) => Ok(Arc::new(RustTreeTuple(
                elts.iter()
                    .map(Self::unflatten)
                    .collect::<Result<Vec<_>, _>>()?,
            )) as CoreIrValue),
            Self::Dict { keys, vals } => {
                let mut entries = BTreeMap::new();
                for (key, val) in keys.iter().zip(vals) {
                    entries.insert(key.clone(), val.unflatten()?);
                }
                Ok(Arc::new(RustTreeDict(entries)) as CoreIrValue)
            }
            Self::Static(static_value) => Ok(Arc::clone(&static_value.val)),
            Self::Singleton(val) => Ok(Arc::clone(val)),
            Self::Filtered(_) => Err(SourceError::new(
                SourceErrorClass::TypeError,
                "Not a FlatTree rusttree or tuple",
            )),
        }
    }

    /// Source `update`: replace every leaf in order.
    pub fn update(&self, new_vals: &[CoreIrValue]) -> Result<FlatTree, SourceError> {
        let n = self.len()?;
        if n != new_vals.len() {
            return Err(SourceError::new(
                SourceErrorClass::AssertionError,
                format!("update expected {n} values, got {}", new_vals.len()),
            ));
        }
        let mut iter = new_vals.iter();
        self.map(&mut |_| Ok(Arc::clone(iter.next().expect("length checked"))))
    }

    /// Source `paths`: replace leaves with their key paths.
    pub fn paths(&self) -> Result<FlatTree, SourceError> {
        let leaf_count = self.vals()?.len();
        let computed = (|| -> Result<Vec<CoreIrValue>, SourceError> {
            let object = self.unflatten()?;
            let (pairs, _) = tracing_registry().flatten_with_path(&object, None)?;
            let mut paths = Vec::with_capacity(pairs.len());
            for (path, _) in pairs {
                paths.push(Arc::new(path) as CoreIrValue);
            }
            Ok(paths)
        })();
        match computed {
            Ok(paths) if paths.len() == leaf_count => self.update(&paths),
            _ => {
                let empty: Vec<CoreIrValue> =
                    vec![Arc::new(Vec::<KeyEntry>::new()) as CoreIrValue; leaf_count];
                self.update(&empty)
            }
        }
    }

    /// Source `__getitem__`: the kept leaf at `index`.
    pub fn get(&self, index: usize) -> Result<CoreIrValue, SourceError> {
        let values = self.vals()?;
        values.get(index).cloned().ok_or_else(|| {
            SourceError::new(SourceErrorClass::IndexError, "tuple index out of range")
        })
    }

    /// Source `vals`: the kept leaves in order.
    pub fn vals(&self) -> Result<Vec<CoreIrValue>, SourceError> {
        let mut out = Vec::new();
        self.map(&mut |leaf| {
            out.push(Arc::clone(&leaf));
            Ok(leaf)
        })?;
        Ok(out)
    }

    /// Source `filter`.
    pub fn filter<F>(&self, f: &mut F) -> Result<FlatTree, SourceError>
    where
        F: FnMut(&CoreIrValue) -> Result<bool, SourceError>,
    {
        let mut mask = Vec::new();
        for leaf in self.vals()? {
            mask.push(f(&leaf)?);
        }
        self.filter_with_mask(&mask)
    }

    /// Source `filter_with_mask`; `true` keeps the leaf.
    pub fn filter_with_mask(&self, mask: &[bool]) -> Result<FlatTree, SourceError> {
        if mask.len() != self.len()? {
            return Err(SourceError::new(
                SourceErrorClass::AssertionError,
                "filter mask length does not match the FlatTree",
            ));
        }
        let mut iter = mask.iter();
        let mapped = self.map(&mut |leaf| {
            let kept = *iter.next().expect("length checked");
            Ok(Arc::new(Either::new(kept, leaf)) as CoreIrValue)
        })?;
        Ok(ft_filtered(mapped))
    }

    /// Source `unfilter`: restore the filtered-out values.
    pub fn unfilter(&self) -> Result<FlatTree, SourceError> {
        match self {
            Self::Tuple(elts) => Ok(Self::Tuple(
                elts.iter()
                    .map(Self::unfilter)
                    .collect::<Result<Vec<_>, _>>()?,
            )),
            Self::Filtered(inner) => inner.map(&mut |leaf| {
                let either = downcast_either(&leaf)?;
                Ok(Arc::clone(either.val()))
            }),
            _ => Err(SourceError::new(
                SourceErrorClass::TypeError,
                "expected a FTTuple or a FTFiltered",
            )),
        }
    }

    /// Source `enumerate`: replace each kept leaf with `(index, leaf)`.
    pub fn enumerate(&self) -> Result<FlatTree, SourceError> {
        let mut index = 0usize;
        self.map(&mut |leaf| {
            let pair = RustTreeTuple(vec![Arc::new(index) as CoreIrValue, leaf]);
            index += 1;
            Ok(Arc::new(pair) as CoreIrValue)
        })
    }
}

/// Source `pack`: build a `FlatTree` from nested tuples/dicts of trees.
pub fn pack(input: PackInput) -> FlatTree {
    match input {
        PackInput::Tree(tree) => tree,
        PackInput::Tuple(elts) => FlatTree::Tuple(elts.into_iter().map(pack).collect()),
        PackInput::Dict(entries) => {
            let mut entries = entries;
            entries.sort_by(|a, b| a.0.cmp(&b.0));
            let keys = entries.iter().map(|(key, _)| key.clone()).collect();
            let vals = entries.into_iter().map(|(_, tree)| pack(tree)).collect();
            FlatTree::Dict { keys, vals }
        }
    }
}

/// Source `pack_args(*args, **kwargs)`.
pub fn pack_args(args: Vec<PackInput>, kwargs: Vec<(String, PackInput)>) -> FlatTree {
    pack(PackInput::Tuple(vec![
        PackInput::Tuple(args),
        PackInput::Dict(kwargs),
    ]))
}

/// Source `flatten`.
pub fn flatten(
    tree: &CoreIrValue,
    is_leaf: Option<&dyn Fn(&CoreIrValue) -> bool>,
    registry: &RustTreeRegistry,
) -> Result<FlatTree, SourceError> {
    let (xs, treedef) = registry.flatten(tree, is_leaf)?;
    Ok(FlatTree::RustTree { xs, treedef })
}

/// Source `flatten_args(*arg_trees)`.
pub fn flatten_args(
    arg_trees: &[CoreIrValue],
    registry: &RustTreeRegistry,
) -> Result<FlatTree, SourceError> {
    let arg_fts = arg_trees
        .iter()
        .map(|tree| Ok(PackInput::from(flatten(tree, None, registry)?)))
        .collect::<Result<Vec<_>, SourceError>>()?;
    Ok(pack(PackInput::Tuple(vec![
        PackInput::Tuple(arg_fts),
        PackInput::Dict(Vec::new()),
    ])))
}

/// Source `statics_mask`: statics on the left, dynamics on the right.
pub fn statics_mask(
    args: &[CoreIrValue],
    kwargs: &IndexMap<String, CoreIrValue>,
    static_argnums: &[isize],
    static_argnames: &[String],
) -> Vec<bool> {
    let num_args = args.len();
    let resolved: Vec<isize> = static_argnums
        .iter()
        .map(|&i| {
            if i < 0 && num_args > 0 {
                i.rem_euclid(num_args as isize)
            } else {
                i
            }
        })
        .collect();
    let mut mask = Vec::with_capacity(num_args + kwargs.len());
    for i in 0..num_args {
        mask.push(resolved.contains(&(i as isize)));
    }
    for key in kwargs.keys() {
        mask.push(static_argnames.contains(key));
    }
    mask
}

fn static_or_flat(
    value: &CoreIrValue,
    is_static: bool,
    registry: &RustTreeRegistry,
) -> Result<FlatTree, SourceError> {
    if is_static {
        Ok(FlatTree::Static(WrapHashably::from_core_value(Arc::clone(
            value,
        ))))
    } else {
        flatten(value, None, registry)
    }
}

/// Source `flatten_static_argnums_argnames`: statics become leaf-less trees.
pub fn flatten_static_argnums_argnames(
    args: &[CoreIrValue],
    kwargs: &IndexMap<String, CoreIrValue>,
    static_argnums: &[isize],
    static_argnames: &[String],
    registry: &RustTreeRegistry,
) -> Result<FlatTree, SourceError> {
    let mask = statics_mask(args, kwargs, static_argnums, static_argnames);
    let mut mask_iter = mask.iter();
    let arg_fts = args
        .iter()
        .map(|value| {
            let is_static = *mask_iter.next().expect("mask covers positional args");
            static_or_flat(value, is_static, registry)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut kw_entries = Vec::with_capacity(kwargs.len());
    for (key, value) in kwargs {
        let is_static = *mask_iter.next().expect("mask covers keyword args");
        kw_entries.push((key.clone(), static_or_flat(value, is_static, registry)?));
    }
    kw_entries.sort_by(|a, b| a.0.cmp(&b.0));
    let keys = kw_entries.iter().map(|(key, _)| key.clone()).collect();
    let vals = kw_entries.into_iter().map(|(_, tree)| tree).collect();
    Ok(FlatTree::Tuple(vec![
        FlatTree::Tuple(arg_fts),
        FlatTree::Dict { keys, vals },
    ]))
}

type VariousTrees = (FlatTree, RustTreeDef, RustTreeDef);

/// Source `flatten_static_argnums_argnames_and_return_various_trees`.
pub fn flatten_static_argnums_argnames_and_return_various_trees(
    args: &[CoreIrValue],
    kwargs: &IndexMap<String, CoreIrValue>,
    static_argnums: &[isize],
    static_argnames: &[String],
) -> Result<VariousTrees, SourceError> {
    let registry = tracing_registry();
    let ans_ft =
        flatten_static_argnums_argnames(args, kwargs, static_argnums, static_argnames, registry)?;
    let mask = statics_mask(args, kwargs, static_argnums, static_argnames);

    let mut mask_iter = mask.iter();
    let mut none_args = Vec::with_capacity(args.len());
    for value in args {
        let is_static = *mask_iter.next().expect("mask covers positional args");
        none_args.push(if is_static {
            rusttree_none()
        } else {
            Arc::clone(value)
        });
    }
    let mut none_kwargs = BTreeMap::new();
    for (key, value) in kwargs {
        let is_static = *mask_iter.next().expect("mask covers keyword args");
        none_kwargs.insert(
            key.clone(),
            if is_static {
                rusttree_none()
            } else {
                Arc::clone(value)
            },
        );
    }
    let none_tree = Arc::new(RustTreeTuple(vec![
        Arc::new(RustTreeTuple(none_args)) as CoreIrValue,
        Arc::new(RustTreeDict(none_kwargs)) as CoreIrValue,
    ])) as CoreIrValue;
    let (_, tree_nones) = registry.flatten(&none_tree, None)?;

    let kept_args: Vec<CoreIrValue> = args
        .iter()
        .zip(mask.iter())
        .filter(|(_, is_static)| !**is_static)
        .map(|(value, _)| Arc::clone(value))
        .collect();
    let mut mask_iter = mask.iter().skip(args.len());
    let mut kept_kwargs = BTreeMap::new();
    for (key, value) in kwargs {
        let is_static = *mask_iter.next().expect("mask covers keyword args");
        if !is_static {
            kept_kwargs.insert(key.clone(), Arc::clone(value));
        }
    }
    let filtered_tree = Arc::new(RustTreeTuple(vec![
        Arc::new(RustTreeTuple(kept_args)) as CoreIrValue,
        Arc::new(RustTreeDict(kept_kwargs)) as CoreIrValue,
    ])) as CoreIrValue;
    let (_, tree_filtered) = registry.flatten(&filtered_tree, None)?;
    Ok((ans_ft, tree_nones, tree_filtered))
}

/// Source `flatten_list`: list elements become singletons.
pub fn flatten_list(xs: Vec<CoreIrValue>) -> FlatTree {
    FlatTree::Tuple(xs.into_iter().map(FlatTree::Singleton).collect())
}

/// Source `nones`.
pub fn nones(n: usize) -> FlatTree {
    flatten_list(vec![rusttree_none(); n])
}

/// Source `zipstar`.
pub fn zipstar(ft: &FlatTree) -> Result<FlatTree, SourceError> {
    let parts = ft.unpack2()?;
    if parts.is_empty() {
        // Source `safe_zip()` with no arguments.
        return Err(SourceError::new(
            SourceErrorClass::TypeError,
            "safe_zip requires at least 1 argument",
        ));
    }
    let arity = parts[0].len();
    if let Some(index) = parts.iter().position(|part| part.len() != arity) {
        let lengths: Vec<String> = parts.iter().map(|part| part.len().to_string()).collect();
        return Err(SourceError::new(
            SourceErrorClass::ValueError,
            format!(
                "safe_zip() argument {index} has length {} but argument 0 has length {}. \
                 All lengths: ({})",
                parts[index].len(),
                arity,
                lengths.join(", ")
            ),
        ));
    }
    let rows = (0..arity)
        .map(|index| FlatTree::Tuple(parts.iter().map(|part| part[index].clone()).collect()))
        .collect();
    Ok(FlatTree::Tuple(rows))
}

/// Source `ft_filtered`.
pub fn ft_filtered(tree: FlatTree) -> FlatTree {
    match tree {
        FlatTree::Tuple(elts) => FlatTree::Tuple(elts.into_iter().map(ft_filtered).collect()),
        other => FlatTree::Filtered(Box::new(other)),
    }
}

/// Source `treedef_to_ft`.
pub fn treedef_to_ft(treedef: &RustTreeDef) -> FlatTree {
    FlatTree::RustTree {
        xs: vec![rusttree_none(); treedef.num_leaves()],
        treedef: treedef.clone(),
    }
}

/// Source `treedef_args_to_ft`.
pub fn treedef_args_to_ft(tree: &RustTreeDef, vals: &[CoreIrValue]) -> Result<FlatTree, SourceError> {
    let elts: Vec<FlatTree> = treedef_children(tree).iter().map(treedef_to_ft).collect();
    FlatTree::Tuple(elts).update(vals)
}

// ---------------------------------------------------------------------------
// Equality, hashing and repr
// ---------------------------------------------------------------------------

/// Python value `repr` for the common scalar cases; opaque handles render as
/// `<value>` because no universal value representation exists yet.
fn value_repr(value: &CoreIrValue) -> String {
    let any = &**value as &dyn Any;
    if let Some(text) = any.downcast_ref::<String>() {
        return format!("'{text}'");
    }
    if let Some(flag) = any.downcast_ref::<bool>() {
        return if *flag { "True" } else { "False" }.to_owned();
    }
    if let Some(number) = any.downcast_ref::<i64>() {
        return number.to_string();
    }
    if let Some(number) = any.downcast_ref::<i32>() {
        return number.to_string();
    }
    if let Some(number) = any.downcast_ref::<u64>() {
        return number.to_string();
    }
    if let Some(number) = any.downcast_ref::<usize>() {
        return number.to_string();
    }
    if let Some(number) = any.downcast_ref::<f64>() {
        return number.to_string();
    }
    if let Some(value) = any.downcast_ref::<RustTreeAuxValue>() {
        return value.repr_str();
    }
    if let Some(either) = any.downcast_ref::<Either<CoreIrValue>>() {
        let side = if either.is_right() { "Right" } else { "Left" };
        return format!("{side}({})", value_repr(either.val()));
    }
    "<value>".to_owned()
}

fn tuple_repr(items: &[String]) -> String {
    if items.len() == 1 {
        format!("({},)", items[0])
    } else {
        format!("({})", items.join(", "))
    }
}

/// Structural equality with source value semantics: host scalars compare by
/// value, statics by their hashable key, everything else by handle identity.
fn values_equal(left: &CoreIrValue, right: &CoreIrValue) -> bool {
    if Arc::ptr_eq(left, right) {
        return true;
    }
    let (a, b) = (&**left as &dyn Any, &**right as &dyn Any);
    if let (Some(a), Some(b)) = (a.downcast_ref::<String>(), b.downcast_ref::<String>()) {
        return a == b;
    }
    if let (Some(a), Some(b)) = (a.downcast_ref::<bool>(), b.downcast_ref::<bool>()) {
        return a == b;
    }
    if let (Some(a), Some(b)) = (a.downcast_ref::<i64>(), b.downcast_ref::<i64>()) {
        return a == b;
    }
    if let (Some(a), Some(b)) = (a.downcast_ref::<i32>(), b.downcast_ref::<i32>()) {
        return a == b;
    }
    if let (Some(a), Some(b)) = (a.downcast_ref::<u64>(), b.downcast_ref::<u64>()) {
        return a == b;
    }
    if let (Some(a), Some(b)) = (a.downcast_ref::<usize>(), b.downcast_ref::<usize>()) {
        return a == b;
    }
    if let (Some(a), Some(b)) = (a.downcast_ref::<f64>(), b.downcast_ref::<f64>()) {
        return a == b;
    }
    false
}

fn either_values_equal(left: &Either<CoreIrValue>, right: &Either<CoreIrValue>) -> bool {
    left.is_right() == right.is_right() && values_equal(left.val(), right.val())
}

fn value_hash<H: Hasher>(value: &CoreIrValue, state: &mut H) {
    let any = &**value as &dyn Any;
    if let Some(text) = any.downcast_ref::<String>() {
        1_u8.hash(state);
        return text.hash(state);
    }
    if let Some(flag) = any.downcast_ref::<bool>() {
        2_u8.hash(state);
        return flag.hash(state);
    }
    if let Some(number) = any.downcast_ref::<i64>() {
        3_u8.hash(state);
        return number.hash(state);
    }
    if let Some(number) = any.downcast_ref::<i32>() {
        4_u8.hash(state);
        return number.hash(state);
    }
    if let Some(number) = any.downcast_ref::<u64>() {
        5_u8.hash(state);
        return number.hash(state);
    }
    if let Some(number) = any.downcast_ref::<usize>() {
        6_u8.hash(state);
        return number.hash(state);
    }
    if let Some(number) = any.downcast_ref::<f64>() {
        // Python hashes equal floats equally; use the bit pattern of the value.
        7_u8.hash(state);
        return number.to_bits().hash(state);
    }
    8_u8.hash(state);
    (Arc::as_ptr(value) as *const () as usize).hash(state);
}

impl PartialEq for FlatTree {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Tuple(left), Self::Tuple(right)) => left == right,
            (Self::Dict { keys: lk, vals: lv }, Self::Dict { keys: rk, vals: rv }) => {
                lk == rk && lv == rv
            }
            (
                Self::RustTree {
                    xs: lx,
                    treedef: lt,
                },
                Self::RustTree {
                    xs: rx,
                    treedef: rt,
                },
            ) => {
                lt == rt
                    && lx.len() == rx.len()
                    && lx.iter().zip(rx.iter()).all(|(a, b)| values_equal(a, b))
            }
            (Self::Singleton(left), Self::Singleton(right)) => values_equal(left, right),
            (Self::Static(left), Self::Static(right)) => left == right,
            (Self::Filtered(left), Self::Filtered(right)) => match (left.vals(), right.vals()) {
                (Ok(lhs), Ok(rhs)) => {
                    lhs.len() == rhs.len()
                        && lhs.iter().zip(rhs.iter()).all(|(a, b)| {
                            match (downcast_either(a).ok(), downcast_either(b).ok()) {
                                (Some(a), Some(b)) => either_values_equal(a, b),
                                _ => values_equal(a, b),
                            }
                        })
                }
                _ => false,
            },
            _ => false,
        }
    }
}

impl Eq for FlatTree {}

impl Hash for FlatTree {
    fn hash<H: Hasher>(&self, state: &mut H) {
        match self {
            Self::Tuple(elts) => {
                0_u8.hash(state);
                elts.hash(state);
            }
            Self::Dict { keys, vals } => {
                1_u8.hash(state);
                keys.hash(state);
                vals.hash(state);
            }
            Self::RustTree { xs, treedef } => {
                2_u8.hash(state);
                treedef.hash(state);
                for value in xs {
                    value_hash(value, state);
                }
            }
            Self::Singleton(value) => {
                3_u8.hash(state);
                value_hash(value, state);
            }
            Self::Static(value) => {
                4_u8.hash(state);
                value.hash(state);
            }
            Self::Filtered(inner) => {
                5_u8.hash(state);
                if let Ok(values) = inner.vals() {
                    for value in values {
                        match downcast_either(&value) {
                            Ok(either) => either_values_equal_key(either, state),
                            Err(_) => value_hash(&value, state),
                        }
                    }
                }
            }
        }
    }
}

fn either_values_equal_key<H: Hasher>(value: &Either<CoreIrValue>, state: &mut H) {
    value.is_right().hash(state);
    value_hash(value.val(), state);
}

impl fmt::Display for FlatTree {
    /// Source `__repr__` of each `FlatTree` case.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Tuple(elts) => {
                let items: Vec<String> = elts.iter().map(ToString::to_string).collect();
                formatter.write_str(&tuple_repr(&items))
            }
            Self::Dict { keys, vals } => {
                let items: Vec<String> = keys
                    .iter()
                    .zip(vals)
                    .map(|(key, value)| format!("'{key}': {value}"))
                    .collect();
                write!(formatter, "{{{}}}", items.join(", "))
            }
            Self::RustTree { xs, treedef } => {
                let items: Vec<String> = xs.iter().map(value_repr).collect();
                write!(
                    formatter,
                    "RustTree(vals=[{}], tree={treedef})",
                    items.join(", ")
                )
            }
            Self::Singleton(value) => formatter.write_str(&value_repr(value)),
            Self::Static(value) => write!(formatter, "Static({})", value_repr(&value.val)),
            Self::Filtered(inner) => write!(formatter, "RightsOnly({inner})"),
        }
    }
}
