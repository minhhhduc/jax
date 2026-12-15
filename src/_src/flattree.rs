//! Functor-style flattened tree ADT from `jax._src.flattree`.

use std::any::Any;
use std::collections::BTreeMap;
use std::sync::Arc;

use super::core::{CoreIrValue, SourceError, SourceErrorClass};
use super::tree_util::{
    PyTreeDef, PyTreeNodeKind, PyTreeValue, tracing_registry, treedef_children,
    treedef_tuple_tracing_registry,
};

/// Tagged disjoint union matching `jax._src.util.Either` for filtered tree leaves.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub enum Either<L, R> {
    Left(L),
    Right(R),
}

impl<L, R> Either<L, R> {
    pub fn left(val: L) -> Self {
        Self::Left(val)
    }

    pub fn right(val: R) -> Self {
        Self::Right(val)
    }

    pub fn is_left(&self) -> bool {
        matches!(self, Self::Left(_))
    }

    pub fn is_right(&self) -> bool {
        matches!(self, Self::Right(_))
    }

    pub fn from_left(self) -> Result<L, SourceError> {
        match self {
            Self::Left(val) => Ok(val),
            Self::Right(_) => Err(SourceError::new(
                SourceErrorClass::TypeError,
                "expected Either::Left",
            )),
        }
    }

    pub fn from_right(self) -> Result<R, SourceError> {
        match self {
            Self::Right(val) => Ok(val),
            Self::Left(_) => Err(SourceError::new(
                SourceErrorClass::TypeError,
                "expected Either::Right",
            )),
        }
    }
}

/// Source `FlatTree`: algebraic data type over tuples, sorted dicts, PyTrees,
/// singletons, static auxiliaries, and masked (`Filtered`) trees.
#[derive(Clone, Debug)]
pub enum FlatTree<T> {
    Tuple(Vec<FlatTree<T>>),
    Dict(Vec<(String, FlatTree<T>)>),
    PyTree {
        vals: Vec<T>,
        treedef: PyTreeDef,
    },
    Singleton(T),
    Static(CoreIrValue),
    Filtered {
        skeleton: Box<FlatTree<()>>,
        items: Vec<Either<CoreIrValue, T>>,
    },
}

impl<T> FlatTree<T> {
    pub fn tuple(elts: Vec<Self>) -> Self {
        Self::Tuple(elts)
    }

    pub fn dict(entries: Vec<(String, Self)>) -> Self {
        pack_dict(entries)
    }

    pub fn pytree(vals: Vec<T>, treedef: PyTreeDef) -> Self {
        Self::PyTree { vals, treedef }
    }

    pub fn singleton(val: T) -> Self {
        Self::Singleton(val)
    }

    pub fn static_val(val: CoreIrValue) -> Self {
        Self::Static(val)
    }

    pub fn len(&self) -> usize {
        match self {
            Self::Tuple(elts) => elts.iter().map(Self::len).sum(),
            Self::Dict(entries) => entries.iter().map(|(_, v)| v.len()).sum(),
            Self::PyTree { vals, .. } => vals.len(),
            Self::Singleton(_) => 1,
            Self::Static(_) => 0,
            Self::Filtered { items, .. } => items.iter().filter(|e| e.is_right()).count(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn vals(&self) -> Vec<&T> {
        fn collect<'a, U>(node: &'a FlatTree<U>, out: &mut Vec<&'a U>) {
            match node {
                FlatTree::Tuple(elts) => {
                    for elt in elts {
                        collect(elt, out);
                    }
                }
                FlatTree::Dict(entries) => {
                    for (_, v) in entries {
                        collect(v, out);
                    }
                }
                FlatTree::PyTree { vals, .. } => out.extend(vals.iter()),
                FlatTree::Singleton(val) => out.push(val),
                FlatTree::Static(_) => {}
                FlatTree::Filtered { items, .. } => {
                    for item in items {
                        if let Either::Right(right) = item {
                            out.push(right);
                        }
                    }
                }
            }
        }
        let mut out = Vec::new();
        collect(self, &mut out);
        out
    }

    pub fn into_vals(self) -> Vec<T> {
        let mut out = Vec::with_capacity(self.len());
        self.map(|val| out.push(val));
        out
    }

    pub fn map<U, F>(self, mut f: F) -> FlatTree<U>
    where
        F: FnMut(T) -> U,
    {
        self.map_inner(&mut f)
    }

    fn map_inner<U, F>(self, f: &mut F) -> FlatTree<U>
    where
        F: FnMut(T) -> U,
    {
        match self {
            Self::Tuple(elts) => {
                FlatTree::Tuple(elts.into_iter().map(|e| e.map_inner(f)).collect())
            }
            Self::Dict(entries) => FlatTree::Dict(
                entries
                    .into_iter()
                    .map(|(k, v)| (k, v.map_inner(f)))
                    .collect(),
            ),
            Self::PyTree { vals, treedef } => FlatTree::PyTree {
                vals: vals.into_iter().map(f).collect(),
                treedef,
            },
            Self::Singleton(val) => FlatTree::Singleton(f(val)),
            Self::Static(val) => FlatTree::Static(val),
            Self::Filtered { skeleton, items } => FlatTree::Filtered {
                skeleton,
                items: items
                    .into_iter()
                    .map(|either| match either {
                        Either::Left(aux) => Either::Left(aux),
                        Either::Right(val) => Either::Right(f(val)),
                    })
                    .collect(),
            },
        }
    }

    pub fn update<U>(
        self,
        new_vals: impl IntoIterator<Item = U>,
    ) -> Result<FlatTree<U>, SourceError> {
        let new_vec: Vec<U> = new_vals.into_iter().collect();
        if new_vec.len() != self.len() {
            return Err(SourceError::new(
                SourceErrorClass::AssertionError,
                format!(
                    "FlatTree::update expected {} values, got {}",
                    self.len(),
                    new_vec.len()
                ),
            ));
        }
        let mut iter = new_vec.into_iter();
        Ok(self.map(|_| iter.next().expect("length checked above")))
    }

    pub fn map2<U, V, F>(
        self,
        t2: impl IntoIterator<Item = U>,
        mut f: F,
    ) -> Result<FlatTree<V>, SourceError>
    where
        F: FnMut(T, U) -> V,
    {
        let t2_vec: Vec<U> = t2.into_iter().collect();
        if t2_vec.len() != self.len() {
            return Err(SourceError::new(
                SourceErrorClass::AssertionError,
                format!(
                    "FlatTree::map2 expected {} values, got {}",
                    self.len(),
                    t2_vec.len()
                ),
            ));
        }
        let mut iter2 = t2_vec.into_iter();
        Ok(self.map(|x1| f(x1, iter2.next().expect("length checked above"))))
    }

    pub fn map3<U, W, V, F>(
        self,
        t2: impl IntoIterator<Item = U>,
        t3: impl IntoIterator<Item = W>,
        mut f: F,
    ) -> Result<FlatTree<V>, SourceError>
    where
        F: FnMut(T, U, W) -> V,
    {
        let t2_vec: Vec<U> = t2.into_iter().collect();
        let t3_vec: Vec<W> = t3.into_iter().collect();
        if t2_vec.len() != self.len() || t3_vec.len() != self.len() {
            return Err(SourceError::new(
                SourceErrorClass::AssertionError,
                format!(
                    "FlatTree::map3 expected {} values, got ({}, {})",
                    self.len(),
                    t2_vec.len(),
                    t3_vec.len()
                ),
            ));
        }
        let mut iter2 = t2_vec.into_iter();
        let mut iter3 = t3_vec.into_iter();
        Ok(self.map(|x1| {
            f(
                x1,
                iter2.next().expect("length checked above"),
                iter3.next().expect("length checked above"),
            )
        }))
    }

    pub fn void(self) -> FlatTree<()> {
        self.map(|_| ())
    }

    pub fn unpackable(&self) -> bool {
        match self {
            Self::Tuple(_) => true,
            Self::PyTree { treedef, .. } => matches!(
                treedef.node_data(),
                Some((PyTreeNodeKind::Tuple | PyTreeNodeKind::List, _))
            ),
            _ => false,
        }
    }

    pub fn unpack(self) -> Result<Vec<Self>, SourceError> {
        match self {
            Self::Tuple(elts) => Ok(elts),
            Self::PyTree { vals, treedef } => {
                let children = treedef_children(&treedef);
                let mut rest = vals;
                let mut out = Vec::with_capacity(children.len());
                for child_td in children {
                    let size = child_td.num_leaves();
                    if size > rest.len() {
                        return Err(SourceError::new(
                            SourceErrorClass::AssertionError,
                            format!(
                                "FlatTree::unpack slice mismatch: need {size}, left {}",
                                rest.len()
                            ),
                        ));
                    }
                    let tail = rest.split_off(size);
                    out.push(Self::PyTree {
                        vals: rest,
                        treedef: child_td,
                    });
                    rest = tail;
                }
                if !rest.is_empty() {
                    return Err(SourceError::new(
                        SourceErrorClass::AssertionError,
                        "FlatTree::unpack had trailing PyTree leaves",
                    ));
                }
                Ok(out)
            }
            Self::Filtered { skeleton, items } => {
                let child_skeletons = skeleton.unpack()?;
                let mut rest = items;
                let mut out = Vec::with_capacity(child_skeletons.len());
                for child_skel in child_skeletons {
                    let size = child_skel.len();
                    if size > rest.len() {
                        return Err(SourceError::new(
                            SourceErrorClass::AssertionError,
                            format!(
                                "FlatTree::unpack(Filtered) slice mismatch: need {size}, left {}",
                                rest.len()
                            ),
                        ));
                    }
                    let tail = rest.split_off(size);
                    out.push(Self::Filtered {
                        skeleton: Box::new(child_skel),
                        items: rest,
                    });
                    rest = tail;
                }
                Ok(out)
            }
            _ => Err(SourceError::new(
                SourceErrorClass::TypeError,
                "Not a FlatTree tuple",
            )),
        }
    }

    pub fn unpack2(self) -> Result<Vec<Vec<Self>>, SourceError> {
        self.unpack()?.into_iter().map(Self::unpack).collect()
    }

    pub fn with_aux(self, aux: CoreIrValue) -> Self {
        pack_tuple(vec![self, Self::Static(aux)])
    }

    pub fn unpack_aux(self) -> Result<(Self, CoreIrValue), SourceError> {
        let mut parts = self.unpack()?;
        if parts.len() != 2 {
            return Err(SourceError::new(
                SourceErrorClass::AssertionError,
                format!("unpack_aux expected 2-tuple, got {} elements", parts.len()),
            ));
        }
        let static_node = parts.pop().expect("len 2");
        let main = parts.pop().expect("len 2");
        match static_node {
            Self::Static(val) => Ok((main, val)),
            _ => Err(SourceError::new(
                SourceErrorClass::AssertionError,
                "unpack_aux expected Static tail",
            )),
        }
    }

    pub fn enumerate(self) -> FlatTree<(usize, T)> {
        let mut idx = 0usize;
        self.map(|val| {
            let cur = idx;
            idx += 1;
            (cur, val)
        })
    }

    pub fn filter_with_mask(self, mask: &[bool]) -> Result<Self, SourceError>
    where
        T: Any + Send + Sync + 'static,
    {
        if mask.len() != self.len() {
            return Err(SourceError::new(
                SourceErrorClass::AssertionError,
                format!(
                    "filter_with_mask length {} does not match FlatTree length {}",
                    mask.len(),
                    self.len()
                ),
            ));
        }
        let mut items = Vec::with_capacity(mask.len());
        let mut mask_iter = mask.iter().copied();
        let skeleton = self.map(|val| {
            if mask_iter.next().expect("mask length checked above") {
                items.push(Either::Right(val));
            } else {
                items.push(Either::Left(Arc::new(val) as CoreIrValue));
            }
        });
        Ok(ft_filtered_from_parts(skeleton, items))
    }

    pub fn filter<F>(self, pred: F) -> Result<Self, SourceError>
    where
        T: Any + Send + Sync + 'static,
        F: FnMut(&T) -> bool,
    {
        let mask: Vec<bool> = self.vals().into_iter().map(pred).collect();
        self.filter_with_mask(&mask)
    }

    pub fn unfilter(self) -> Result<FlatTree<CoreIrValue>, SourceError>
    where
        T: Any + Send + Sync + 'static,
    {
        match self {
            Self::Tuple(elts) => Ok(FlatTree::Tuple(
                elts.into_iter()
                    .map(Self::unfilter)
                    .collect::<Result<Vec<_>, _>>()?,
            )),
            Self::Filtered { skeleton, items } => {
                let merged: Vec<CoreIrValue> = items
                    .into_iter()
                    .map(|either| match either {
                        Either::Left(aux) => aux,
                        Either::Right(val) => Arc::new(val) as CoreIrValue,
                    })
                    .collect();
                skeleton.update(merged)
            }
            _ => Err(SourceError::new(
                SourceErrorClass::TypeError,
                "expected a Tuple or a Filtered FlatTree",
            )),
        }
    }

    pub fn treedef(&self) -> Result<PyTreeDef, SourceError> {
        match self {
            Self::Tuple(elts) => {
                let tds: Vec<PyTreeDef> =
                    elts.iter().map(Self::treedef).collect::<Result<_, _>>()?;
                Ok(treedef_tuple_tracing_registry(&tds))
            }
            Self::Dict(entries) => {
                let mut map = BTreeMap::new();
                for (k, sub) in entries {
                    let td = sub.treedef()?;
                    let dummy =
                        td.unflatten(vec![Arc::new(0_i32) as PyTreeValue; td.num_leaves()])?;
                    map.insert(k.clone(), dummy);
                }
                let dict_val: PyTreeValue = Arc::new(map);
                let (_, td) = tracing_registry().flatten(&dict_val, None)?;
                Ok(td)
            }
            Self::PyTree { treedef, .. } => Ok(treedef.clone()),
            Self::Singleton(_) | Self::Static(_) => {
                let leaf: PyTreeValue = Arc::new(0_i32);
                let (_, td) = tracing_registry().flatten(&leaf, None)?;
                Ok(td)
            }
            Self::Filtered { skeleton, .. } => skeleton.treedef(),
        }
    }
}

impl<A, B> FlatTree<(A, B)>
where
    A: Clone,
    B: Clone,
{
    /// Source `unzip2`: split `FlatTree<(A, B)>` into `(FlatTree<A>, FlatTree<B>)`.
    pub fn unzip2(self) -> (FlatTree<A>, FlatTree<B>) {
        let mut ys = Vec::with_capacity(self.len());
        let mut zs = Vec::with_capacity(self.len());
        let shape = self.map(|(y, z)| {
            ys.push(y);
            zs.push(z);
        });
        let mut y_iter = ys.into_iter();
        let mut z_iter = zs.into_iter();
        let left = shape
            .clone()
            .map(|()| y_iter.next().expect("matching unzip2 len"));
        let right = shape.map(|()| z_iter.next().expect("matching unzip2 len"));
        (left, right)
    }
}

impl<T: PartialEq> PartialEq for FlatTree<T> {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Tuple(a), Self::Tuple(b)) => a == b,
            (Self::Dict(a), Self::Dict(b)) => {
                a.len() == b.len()
                    && a.iter()
                        .zip(b)
                        .all(|((ka, va), (kb, vb))| ka == kb && va == vb)
            }
            (
                Self::PyTree {
                    vals: va,
                    treedef: ta,
                },
                Self::PyTree {
                    vals: vb,
                    treedef: tb,
                },
            ) => va == vb && ta == tb,
            (Self::Singleton(a), Self::Singleton(b)) => a == b,
            (Self::Static(a), Self::Static(b)) => Arc::ptr_eq(a, b),
            (
                Self::Filtered {
                    skeleton: sa,
                    items: ia,
                },
                Self::Filtered {
                    skeleton: sb,
                    items: ib,
                },
            ) => sa == sb && ia.len() == ib.len() && self.vals() == other.vals(),
            _ => false,
        }
    }
}

/// Source `pack`: construct a `Tuple` FlatTree from child `FlatTree`s.
pub fn pack_tuple<T>(elts: Vec<FlatTree<T>>) -> FlatTree<T> {
    FlatTree::Tuple(elts)
}

/// Source `pack` on dicts: construct a `Dict` FlatTree with keys sorted ascending.
pub fn pack_dict<T>(mut entries: Vec<(String, FlatTree<T>)>) -> FlatTree<T> {
    entries.sort_by(|(ka, _), (kb, _)| ka.cmp(kb));
    FlatTree::Dict(entries)
}

/// Source `flatten_list`: treat elements of `xs` as singleton leaves inside a tuple FlatTree.
pub fn flatten_list<T>(xs: impl IntoIterator<Item = T>) -> FlatTree<T> {
    FlatTree::Tuple(xs.into_iter().map(FlatTree::Singleton).collect())
}

/// Source `nones`: return a `FlatTree` of `n` `()` singleton leaves.
pub fn nones(n: usize) -> FlatTree<()> {
    flatten_list(std::iter::repeat_n((), n))
}

/// Source `zipstar`: transpose a tuple of unpackable `FlatTree`s into a tuple of tuples.
pub fn zipstar<T>(ft: FlatTree<T>) -> Result<FlatTree<T>, SourceError> {
    let rows = ft.unpack2()?;
    if rows.is_empty() {
        return Ok(FlatTree::Tuple(Vec::new()));
    }
    let width = rows[0].len();
    if rows.iter().any(|row| row.len() != width) {
        return Err(SourceError::new(
            SourceErrorClass::ValueError,
            "zipstar requires uniform inner unpack widths",
        ));
    }
    let mut cols: Vec<Vec<FlatTree<T>>> =
        (0..width).map(|_| Vec::with_capacity(rows.len())).collect();
    for row in rows {
        for (col_idx, item) in row.into_iter().enumerate() {
            cols[col_idx].push(item);
        }
    }
    Ok(FlatTree::Tuple(
        cols.into_iter().map(FlatTree::Tuple).collect(),
    ))
}

/// Wrap `FlatTree<Either<CoreIrValue, T>>` into `Tuple`/`Filtered` form matching `ft_filtered`.
pub fn ft_filtered<T>(tree: FlatTree<Either<CoreIrValue, T>>) -> FlatTree<T> {
    match tree {
        FlatTree::Tuple(elts) => FlatTree::Tuple(elts.into_iter().map(ft_filtered).collect()),
        other => {
            let mut items = Vec::with_capacity(other.len());
            let skeleton = other.map(|item| items.push(item));
            FlatTree::Filtered {
                skeleton: Box::new(skeleton),
                items,
            }
        }
    }
}

fn ft_filtered_from_parts<T>(
    skeleton: FlatTree<()>,
    items: Vec<Either<CoreIrValue, T>>,
) -> FlatTree<T> {
    match skeleton {
        FlatTree::Tuple(elts) => {
            let mut rest = items;
            let mut out = Vec::with_capacity(elts.len());
            for elt in elts {
                let len = elt.len();
                let tail = rest.split_off(len);
                out.push(ft_filtered_from_parts(elt, rest));
                rest = tail;
            }
            FlatTree::Tuple(out)
        }
        other => FlatTree::Filtered {
            skeleton: Box::new(other),
            items,
        },
    }
}

/// Source `statics_mask`: boolean mask with `true` for static positional/keyword arguments.
pub fn statics_mask(
    num_args: usize,
    kwarg_keys: &[String],
    static_argnums: &[isize],
    static_argnames: &[String],
) -> Result<Vec<bool>, SourceError> {
    let mut resolved_nums = Vec::with_capacity(static_argnums.len());
    for &idx in static_argnums {
        let normalized = if idx < 0 && num_args > 0 {
            let shifted = (num_args as isize) + idx;
            usize::try_from(shifted).map_err(|_| {
                SourceError::new(
                    SourceErrorClass::IndexError,
                    format!("static_argnum {idx} out of range for {num_args} args"),
                )
            })?
        } else {
            usize::try_from(idx).map_err(|_| {
                SourceError::new(
                    SourceErrorClass::IndexError,
                    format!("static_argnum {idx} out of range for {num_args} args"),
                )
            })?
        };
        resolved_nums.push(normalized);
    }
    let mut mask = Vec::with_capacity(num_args + kwarg_keys.len());
    for i in 0..num_args {
        mask.push(resolved_nums.contains(&i));
    }
    for k in kwarg_keys {
        mask.push(static_argnames.contains(k));
    }
    Ok(mask)
}

/// Source `treedef_to_ft`: build a `()`-filled `FlatTree` with shape `treedef`.
pub fn treedef_to_ft(treedef: PyTreeDef) -> FlatTree<()> {
    let vals = vec![(); treedef.num_leaves()];
    FlatTree::PyTree { vals, treedef }
}

/// Source `treedef_args_to_ft`: split `vals` across child treedefs of an argument tuple treedef.
pub fn treedef_args_to_ft<T>(
    treedef: &PyTreeDef,
    vals: Vec<T>,
) -> Result<FlatTree<T>, SourceError> {
    let arg_trees = treedef_children(treedef);
    let parts: Vec<FlatTree<()>> = arg_trees.into_iter().map(treedef_to_ft).collect();
    FlatTree::Tuple(parts).update(vals)
}
