use super::*;

pub fn flatten_one_level(
    tree: &RustTreeValue,
) -> Result<(Vec<RustTreeValue>, RustTreeAuxValue), SourceError> {
    default_registry().flatten_one_level(tree)?.ok_or_else(|| {
        SourceError::new(SourceErrorClass::ValueError, "can't tree-flatten leaf type")
    })
}

pub fn flatten_one_level_with_keys(
    tree: &RustTreeValue,
) -> Result<(Vec<KeyLeafPair>, RustTreeAuxValue), SourceError> {
    default_registry()
        .flatten_one_level_with_keys(tree)?
        .ok_or_else(|| {
            SourceError::new(SourceErrorClass::ValueError, "can't tree-flatten leaf type")
        })
}

pub fn tree_map<F>(
    mut f: F,
    tree: &RustTreeValue,
    rest: &[&RustTreeValue],
    is_leaf: Option<&dyn Fn(&RustTreeValue) -> bool>,
) -> Result<RustTreeValue, SourceError>
where
    F: FnMut(&[RustTreeValue]) -> Result<RustTreeValue, SourceError>,
{
    let (leaves, treedef) = tree_flatten(tree, is_leaf)?;
    let mut all_leaves: Vec<Vec<RustTreeValue>> = Vec::with_capacity(1 + rest.len());
    all_leaves.push(leaves);
    for other in rest {
        all_leaves.push(treedef.flatten_up_to(other)?);
    }
    let num_leaves = all_leaves[0].len();
    let mut mapped = Vec::with_capacity(num_leaves);
    for idx in 0..num_leaves {
        let args: Vec<RustTreeValue> = all_leaves.iter().map(|v| Arc::clone(&v[idx])).collect();
        mapped.push(f(&args)?);
    }
    treedef.unflatten(mapped)
}

pub fn tree_flatten_with_path(
    tree: &RustTreeValue,
    is_leaf: Option<IsLeafWithPathFn<'_>>,
) -> Result<(Vec<(KeyPath, Leaf)>, RustTreeDef), SourceError> {
    default_registry().flatten_with_path(tree, is_leaf)
}

pub fn tree_leaves_with_path(
    tree: &RustTreeValue,
    is_leaf: Option<IsLeafWithPathFn<'_>>,
) -> Result<Vec<(KeyPath, Leaf)>, SourceError> {
    Ok(tree_flatten_with_path(tree, is_leaf)?.0)
}

pub fn generate_key_paths(
    tree: &RustTreeValue,
    is_leaf: Option<IsLeafWithPathFn<'_>>,
) -> Result<Vec<(KeyPath, Leaf)>, SourceError> {
    tree_leaves_with_path(tree, is_leaf)
}

pub fn tree_map_with_path<F>(
    mut f: F,
    tree: &RustTreeValue,
    rest: &[&RustTreeValue],
    is_leaf: Option<IsLeafWithPathFn<'_>>,
) -> Result<RustTreeValue, SourceError>
where
    F: FnMut(&[KeyEntry], &[RustTreeValue]) -> Result<RustTreeValue, SourceError>,
{
    let (keypath_leaves, treedef) = tree_flatten_with_path(tree, is_leaf)?;
    let mut all_leaves: Vec<Vec<RustTreeValue>> = Vec::with_capacity(1 + rest.len());
    let (paths, first_leaves): (Vec<KeyPath>, Vec<RustTreeValue>) =
        keypath_leaves.into_iter().unzip();
    all_leaves.push(first_leaves);
    for other in rest {
        all_leaves.push(treedef.flatten_up_to(other)?);
    }
    let mut mapped = Vec::with_capacity(paths.len());
    for (idx, path) in paths.iter().enumerate() {
        let args: Vec<RustTreeValue> = all_leaves.iter().map(|v| Arc::clone(&v[idx])).collect();
        mapped.push(f(path, &args)?);
    }
    treedef.unflatten(mapped)
}

pub fn tree_transpose(
    outer_treedef: &RustTreeDef,
    inner_treedef: Option<&RustTreeDef>,
    rusttree_to_transpose: &RustTreeValue,
) -> Result<RustTreeValue, SourceError> {
    let (flat, treedef) = tree_flatten(rusttree_to_transpose, None)?;
    let inferred;
    let inner_treedef = match inner_treedef {
        Some(td) => td,
        None => {
            let subtrees = outer_treedef.flatten_up_to(rusttree_to_transpose)?;
            let first = subtrees.first().ok_or_else(|| {
                SourceError::new(
                    SourceErrorClass::ValueError,
                    "cannot infer inner_treedef for empty outer_treedef",
                )
            })?;
            inferred = tree_structure(first, None)?;
            &inferred
        }
    };
    let inner_size = inner_treedef.num_leaves();
    let outer_size = outer_treedef.num_leaves();
    if treedef.num_leaves() != inner_size * outer_size {
        let expected_treedef = outer_treedef.compose(inner_treedef);
        return Err(SourceError::new(
            SourceErrorClass::TypeError,
            format!("Mismatch\n{treedef}\n != \n{expected_treedef}"),
        ));
    }
    let mut subtrees = Vec::with_capacity(inner_size);
    for inner_idx in 0..inner_size {
        let mut outer_leaves = Vec::with_capacity(outer_size);
        for outer_idx in 0..outer_size {
            outer_leaves.push(Arc::clone(&flat[outer_idx * inner_size + inner_idx]));
        }
        subtrees.push(outer_treedef.unflatten(outer_leaves)?);
    }
    inner_treedef.unflatten(subtrees)
}

pub fn tree_reduce<T, F>(
    mut function: F,
    tree: &RustTreeValue,
    initializer: Option<T>,
    is_leaf: Option<&dyn Fn(&RustTreeValue) -> bool>,
) -> Result<T, SourceError>
where
    F: FnMut(T, RustTreeValue) -> Result<T, SourceError>,
    T: Clone,
{
    let leaves = tree_leaves(tree, is_leaf)?;
    let mut iter = leaves.into_iter();
    let Some(first) = (match initializer {
        Some(init) => Some(init),
        None => {
            return Err(SourceError::new(
                SourceErrorClass::TypeError,
                "tree_reduce requires an initializer when leaves are dynamically typed",
            ));
        }
    }) else {
        unreachable!()
    };
    let mut acc = first;
    for leaf in &mut iter {
        acc = function(acc, leaf)?;
    }
    Ok(acc)
}

/// Source `tree_reduce_associative`: binary logarithmic-depth reduction.
pub fn tree_reduce_associative<T, F, L>(
    mut operation: F,
    mut leaf_map: L,
    tree: &RustTreeValue,
    identity: Option<T>,
    is_leaf: Option<&dyn Fn(&RustTreeValue) -> bool>,
) -> Result<T, SourceError>
where
    F: FnMut(T, T) -> Result<T, SourceError>,
    L: FnMut(RustTreeValue) -> Result<T, SourceError>,
{
    let leaves = tree_leaves(tree, is_leaf)?;
    if leaves.is_empty() {
        return identity.ok_or_else(|| {
            SourceError::new(
                SourceErrorClass::TypeError,
                "Must specify identity for parallel reduction of empty sequence.",
            )
        });
    }
    let mapped: Vec<T> = leaves
        .into_iter()
        .map(&mut leaf_map)
        .collect::<Result<Vec<_>, _>>()?;
    fn parallel_reduce<T, F>(seq: Vec<T>, op: &mut F) -> Result<T, SourceError>
    where
        F: FnMut(T, T) -> Result<T, SourceError>,
    {
        let len = seq.len();
        if len == 1 {
            return Ok(seq.into_iter().next().expect("len == 1"));
        }
        let mid = len / 2;
        let mut iter = seq.into_iter();
        let left: Vec<T> = iter.by_ref().take(mid).collect();
        let right: Vec<T> = iter.collect();
        let a = parallel_reduce(left, op)?;
        let b = parallel_reduce(right, op)?;
        op(a, b)
    }
    parallel_reduce(mapped, &mut operation)
}

pub fn tree_all<P>(
    tree: &RustTreeValue,
    mut truthy: P,
    is_leaf: Option<&dyn Fn(&RustTreeValue) -> bool>,
) -> Result<bool, SourceError>
where
    P: FnMut(&RustTreeValue) -> Result<bool, SourceError>,
{
    for leaf in tree_leaves(tree, is_leaf)? {
        if !truthy(&leaf)? {
            return Ok(false);
        }
    }
    Ok(true)
}

pub fn broadcast_flattened_prefix_with_treedef(
    prefix_leaves: &[RustTreeValue],
    prefix_treedef: &RustTreeDef,
    full_treedef: &RustTreeDef,
) -> Result<Vec<RustTreeValue>, SourceError> {
    let mut ret = Vec::with_capacity(full_treedef.num_leaves());
    fn broadcast_rec(
        prefix_leaves: &[RustTreeValue],
        leaf_start: usize,
        leaf_end: usize,
        prefix_td: &RustTreeDef,
        full_td: &RustTreeDef,
        ret: &mut Vec<RustTreeValue>,
    ) -> Result<(), SourceError> {
        if prefix_td.is_strict_leaf() {
            if leaf_end - leaf_start != 1 {
                return Err(SourceError::new(
                    SourceErrorClass::AssertionError,
                    "prefix leaf slice must have length 1",
                ));
            }
            for _ in 0..full_td.num_leaves() {
                ret.push(Arc::clone(&prefix_leaves[leaf_start]));
            }
            return Ok(());
        }
        if full_td.is_strict_leaf() {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                "`prefix_treedef` is not a prefix of `full_treedef`",
            ));
        }
        let p_data = prefix_td.node_data();
        let f_data = full_td.node_data();
        if p_data != f_data {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                format!("expected {f_data:?}, got {p_data:?}"),
            ));
        }
        let p_children = prefix_td.children();
        let f_children = full_td.children();
        if p_children.len() != f_children.len() {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                "prefix child count mismatch",
            ));
        }
        let mut prefix_i = leaf_start;
        for (p_child, f_child) in p_children.iter().zip(f_children.iter()) {
            let n = p_child.num_leaves();
            broadcast_rec(prefix_leaves, prefix_i, prefix_i + n, p_child, f_child, ret)?;
            prefix_i += n;
        }
        Ok(())
    }
    broadcast_rec(
        prefix_leaves,
        0,
        prefix_leaves.len(),
        prefix_treedef,
        full_treedef,
        &mut ret,
    )?;
    Ok(ret)
}

pub fn broadcast_prefix(
    prefix_tree: &RustTreeValue,
    full_tree: &RustTreeValue,
    is_leaf: Option<&dyn Fn(&RustTreeValue) -> bool>,
) -> Result<Vec<RustTreeValue>, SourceError> {
    let (prefix_leaves, prefix_td) = tree_flatten(prefix_tree, is_leaf)?;
    let full_td = tree_structure(full_tree, None)?;
    broadcast_flattened_prefix_with_treedef(&prefix_leaves, &prefix_td, &full_td)
}

pub fn prefix_errors(
    prefix_tree: &RustTreeValue,
    full_tree: &RustTreeValue,
    is_leaf: Option<&dyn Fn(&RustTreeValue) -> bool>,
) -> Result<Vec<String>, SourceError> {
    let (_, prefix_td) = tree_flatten(prefix_tree, is_leaf)?;
    let (_, full_td) = tree_flatten(full_tree, None)?;
    let mut errors = Vec::new();
    fn collect_errors(
        prefix_td: &RustTreeDef,
        full_td: &RustTreeDef,
        path: &str,
        errors: &mut Vec<String>,
    ) {
        if prefix_td.is_strict_leaf() {
            return;
        }
        if full_td.is_strict_leaf() {
            errors.push(format!(
                "rusttree at {path} is a leaf in the full tree, but the prefix has node {:?}",
                prefix_td.node_data().map(|(k, _)| k)
            ));
            return;
        }
        let p_data = prefix_td.node_data();
        let f_data = full_td.node_data();
        if p_data != f_data {
            errors.push(format!(
                "rusttree node mismatch at {path}: expected {f_data:?}, got {p_data:?}"
            ));
            return;
        }
        let p_children = prefix_td.children();
        let f_children = full_td.children();
        if p_children.len() != f_children.len() {
            errors.push(format!(
                "rusttree arity mismatch at {path}: expected {} children, got {}",
                f_children.len(),
                p_children.len()
            ));
            return;
        }
        for (i, (pc, fc)) in p_children.iter().zip(f_children.iter()).enumerate() {
            let child_path = format!("{path}[{i}]");
            collect_errors(pc, fc, &child_path, errors);
        }
    }
    collect_errors(&prefix_td, &full_td, "root", &mut errors);
    Ok(errors)
}

/// A structural difference reported by [`equality_errors`].
pub type EqualityError = (KeyPath, String, String, String);

#[derive(Debug)]
struct EqualityLeaf;

#[derive(Clone, Debug, Eq, PartialEq)]
enum EqualityTypeKind {
    None,
    Tuple,
    List,
    Dict,
    Custom(TypeId),
    Leaf(TypeId),
}

struct EqualityTask {
    path: KeyPath,
    tree1: RustTreeValue,
    tree2: RustTreeValue,
}

/// Lazy structural-difference iterator matching source generator evaluation.
pub struct EqualityErrors<'a> {
    tasks: Vec<EqualityTask>,
    is_leaf: Option<&'a dyn Fn(&RustTreeValue) -> bool>,
}

impl EqualityErrors<'_> {
    fn fail(&mut self, error: SourceError) -> Option<Result<EqualityError, SourceError>> {
        self.tasks.clear();
        Some(Err(error))
    }
}

impl Iterator for EqualityErrors<'_> {
    type Item = Result<EqualityError, SourceError>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            let EqualityTask { path, tree1, tree2 } = self.tasks.pop()?;
            let td1 = match tree_structure(&tree1, self.is_leaf) {
                Ok(treedef) => treedef,
                Err(error) => return self.fail(error),
            };
            let strict1 = td1.is_strict_leaf();
            let td2 = if strict1 {
                match tree_structure(&tree2, self.is_leaf) {
                    Ok(treedef) => Some(treedef),
                    Err(error) => return self.fail(error),
                }
            } else {
                None
            };
            if strict1 && td2.as_ref().is_some_and(RustTreeDef::is_strict_leaf) {
                continue;
            }

            let type1 = equality_type_kind(&tree1);
            let type2 = equality_type_kind(&tree2);
            if type1 != type2 {
                return Some(Ok((
                    path,
                    equality_type_label(&tree1, Some(&td1)),
                    equality_type_label(&tree2, td2.as_ref()),
                    "their Python types differ".to_owned(),
                )));
            }

            if let (Some((name1, len1)), Some((name2, len2))) =
                (equality_sequence_len(&tree1), equality_sequence_len(&tree2))
                && len1 != len2
            {
                return Some(Ok((
                    path,
                    format!("{name1} of length {len1}"),
                    format!("{name2} of length {len2}"),
                    "the lengths do not match".to_owned(),
                )));
            }

            let (children1, metadata1) = match flatten_one_level(&tree1) {
                Ok(level) => level,
                Err(error) => return self.fail(error),
            };
            let (children2, metadata2) = match flatten_one_level(&tree2) {
                Ok(level) => level,
                Err(error) => return self.fail(error),
            };
            let keys1 = match equality_child_keys(&tree1) {
                Ok(keys) => keys,
                Err(error) => return self.fail(error),
            };
            let keys2 = match equality_child_keys(&tree2) {
                Ok(keys) => keys,
                Err(error) => return self.fail(error),
            };
            let label1 = equality_type_label(&tree1, Some(&td1));
            let label2 = equality_type_label(&tree2, td2.as_ref());
            if children1.len() != children2.len() {
                let mut diff = Vec::new();
                for key in keys1.iter().chain(keys2.iter()) {
                    if !keys1.contains(key) || !keys2.contains(key) {
                        let rendered = equality_key_repr(key);
                        if !diff.contains(&rendered) {
                            diff.push(rendered);
                        }
                    }
                }
                let explanation = if diff.is_empty() {
                    "the numbers of children do not match".to_owned()
                } else {
                    format!(
                        "the numbers of children do not match, with the symmetric difference of key sets: {{{}}}",
                        diff.join(" ")
                    )
                };
                return Some(Ok((
                    path,
                    format!(
                        "{label1} with {} child{}",
                        children1.len(),
                        if children1.len() == 1 { "" } else { "ren" }
                    ),
                    format!(
                        "{label2} with {} child{}",
                        children2.len(),
                        if children2.len() == 1 { "" } else { "ren" }
                    ),
                    explanation,
                )));
            }
            if metadata1 != metadata2 {
                return Some(Ok((
                    path,
                    format!("{label1} with rusttree metadata {}", metadata1.repr_str()),
                    format!("{label2} with rusttree metadata {}", metadata2.repr_str()),
                    "the rusttree node metadata does not match".to_owned(),
                )));
            }
            if keys1 != keys2 {
                return self.fail(SourceError::new(
                    SourceErrorClass::AssertionError,
                    format!("equal rusttree nodes gave different tree keys: {keys1:?} and {keys2:?}"),
                ));
            }
            for ((key, child1), child2) in keys1.into_iter().zip(children1).zip(children2).rev() {
                let mut child_path = path.clone();
                child_path.push(key);
                self.tasks.push(EqualityTask {
                    path: child_path,
                    tree1: child1,
                    tree2: child2,
                });
            }
        }
    }
}

fn equality_type_kind(value: &RustTreeValue) -> EqualityTypeKind {
    let any = &**value as &dyn Any;
    if any.is::<RustTreeNone>() || any.is::<()>() {
        EqualityTypeKind::None
    } else if any.is::<RustTreeTuple>() || any.is::<JaxprTuple>() {
        EqualityTypeKind::Tuple
    } else if any.is::<RustTreeList>() || any.is::<Vec<RustTreeValue>>() {
        EqualityTypeKind::List
    } else if any.is::<RustTreeDict>() || any.is::<IndexMap<String, RustTreeValue>>() {
        EqualityTypeKind::Dict
    } else if default_registry().is_node(any.type_id()) {
        EqualityTypeKind::Custom(any.type_id())
    } else {
        EqualityTypeKind::Leaf(any.type_id())
    }
}

fn equality_type_label(value: &RustTreeValue, treedef: Option<&RustTreeDef>) -> String {
    if (&**value as &dyn Any).is::<EqualityLeaf>() {
        return "rusttree leaf".to_owned();
    }
    match equality_type_kind(value) {
        EqualityTypeKind::None => "<class 'NoneType'>".to_owned(),
        EqualityTypeKind::Tuple => "<class 'tuple'>".to_owned(),
        EqualityTypeKind::List => "<class 'list'>".to_owned(),
        EqualityTypeKind::Dict => "<class 'dict'>".to_owned(),
        EqualityTypeKind::Custom(type_id) => {
            let name = treedef
                .and_then(|td| td.nodes.last())
                .and_then(|node| node.custom_name.clone())
                .or_else(|| {
                    default_registry()
                        .custom_registration(type_id)
                        .map(|reg| reg.type_name)
                })
                .unwrap_or_else(|| "custom RustTree node".to_owned());
            format!("<class '{name}'>")
        }
        EqualityTypeKind::Leaf(_) => format!(
            "<class '{}'>",
            std::any::type_name_of_val(&**value as &dyn Any)
        ),
    }
}

fn equality_sequence_len(value: &RustTreeValue) -> Option<(&'static str, usize)> {
    let any = &**value as &dyn Any;
    if let Some(tuple) = any.downcast_ref::<RustTreeTuple>() {
        Some(("tuple", tuple.0.len()))
    } else if let Some(tuple) = any.downcast_ref::<JaxprTuple>() {
        Some(("tuple", tuple.items().len()))
    } else if let Some(list) = any.downcast_ref::<RustTreeList>() {
        Some(("list", list.0.len()))
    } else {
        any.downcast_ref::<Vec<RustTreeValue>>()
            .map(|list| ("list", list.len()))
    }
}

fn equality_key_repr(key: &KeyEntry) -> String {
    match key {
        KeyEntry::Dict(key) => python_repr(&key.key),
        KeyEntry::Sequence(key) => key.idx.to_string(),
        KeyEntry::GetAttr(key) => python_repr(&key.name),
        KeyEntry::FlattenedIndex(key) => key.key.to_string(),
        KeyEntry::Custom(key) => key.clone(),
    }
}

fn equality_child_keys(value: &RustTreeValue) -> Result<Vec<KeyEntry>, SourceError> {
    let treedef = tree_structure(value, None)?;
    if treedef.is_strict_leaf() {
        return Err(SourceError::new(SourceErrorClass::AssertionError, ""));
    }
    let (pairs, _) = flatten_one_level_with_keys(value)?;
    Ok(pairs.into_iter().map(|(key, _)| key).collect())
}
/// Lazily describe structural differences between two RustTrees.
pub fn equality_errors<'a>(
    tree1: &RustTreeValue,
    tree2: &RustTreeValue,
    is_leaf: Option<&'a dyn Fn(&RustTreeValue) -> bool>,
) -> EqualityErrors<'a> {
    EqualityErrors {
        tasks: vec![EqualityTask {
            path: Vec::new(),
            tree1: Arc::clone(tree1),
            tree2: Arc::clone(tree2),
        }],
        is_leaf,
    }
}

/// Eagerly unflatten treedefs, then lazily describe their differences.
pub fn equality_errors_rusttreedef(
    tree1: &RustTreeDef,
    tree2: &RustTreeDef,
) -> Result<EqualityErrors<'static>, SourceError> {
    let leaf = Arc::new(EqualityLeaf) as RustTreeValue;
    let tree1 = tree1.unflatten(vec![Arc::clone(&leaf); tree1.num_leaves()])?;
    let tree2 = tree2.unflatten(vec![Arc::clone(&leaf); tree2.num_leaves()])?;
    Ok(equality_errors(&tree1, &tree2, None))
}
pub fn tree_broadcast(
    prefix_tree: &RustTreeValue,
    full_tree: &RustTreeValue,
    is_leaf: Option<&dyn Fn(&RustTreeValue) -> bool>,
) -> Result<RustTreeValue, SourceError> {
    let (leaves, prefix_td) = tree_flatten(prefix_tree, is_leaf)?;
    let full_td = tree_structure(full_tree, None)?;
    let mut result = Vec::with_capacity(full_td.num_leaves());
    for (x, subtree) in leaves.into_iter().zip(prefix_td.flatten_up_to(full_tree)?) {
        let count = tree_structure(&subtree, None)?.num_leaves();
        for _ in 0..count {
            result.push(Arc::clone(&x));
        }
    }
    full_td.unflatten(result)
}

/// Thin adapter connecting a Rust RustTree value to [`DebugInfo::set_result_paths`].
pub struct RustTreeKeyPaths<'a>(pub &'a RustTreeValue);

impl KeyPathProvider for RustTreeKeyPaths<'_> {
    fn generate_key_paths(&self) -> Result<Vec<String>, SourceError> {
        Ok(generate_key_paths(self.0, None)?
            .into_iter()
            .map(|(kp, _)| keystr(&kp, false, ""))
            .collect())
    }
}
