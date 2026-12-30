use super::*;

/// Structural blueprint of a RustTree stored in post-order traversal order.
#[derive(Clone)]
pub struct RustTreeDef {
    pub(super) nodes: Arc<[RustTreeNodeSpec]>,
    pub(super) registry: RustTreeRegistry,
}

impl PartialEq for RustTreeDef {
    fn eq(&self, other: &Self) -> bool {
        self.nodes == other.nodes
    }
}

impl Eq for RustTreeDef {}

impl Hash for RustTreeDef {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.nodes.hash(state);
    }
}

impl RustTreeDef {
    pub fn num_leaves(&self) -> usize {
        self.nodes.last().map_or(0, |n| n.num_leaves)
    }

    pub fn num_nodes(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_leaf(&self) -> bool {
        self.num_nodes() == 1
    }

    pub fn is_strict_leaf(&self) -> bool {
        self.num_nodes() == 1 && self.num_leaves() == 1
    }

    pub fn node_data(&self) -> Option<(&RustTreeNodeKind, &RustTreeAuxValue)> {
        self.nodes.last().map(|n| (&n.kind, &n.aux_data))
    }

    pub fn registry(&self) -> &RustTreeRegistry {
        &self.registry
    }

    pub fn children(&self) -> Vec<RustTreeDef> {
        let Some(root) = self.nodes.last() else {
            return Vec::new();
        };
        let mut children = Vec::with_capacity(root.arity);
        let mut end = self.nodes.len() - 1;
        for _ in 0..root.arity {
            let child_len = self.nodes[end - 1].num_nodes;
            let start = end - child_len;
            children.push(RustTreeDef {
                nodes: Arc::from(&self.nodes[start..end]),
                registry: self.registry.clone(),
            });
            end = start;
        }
        children.reverse();
        children
    }

    pub fn tuple(registry: &RustTreeRegistry, treedefs: &[RustTreeDef]) -> Self {
        let total_nodes: usize = treedefs.iter().map(RustTreeDef::num_nodes).sum();
        let total_leaves: usize = treedefs.iter().map(RustTreeDef::num_leaves).sum();
        let mut nodes = Vec::with_capacity(total_nodes + 1);
        for td in treedefs {
            nodes.extend(td.nodes.iter().cloned());
        }
        nodes.push(RustTreeNodeSpec {
            kind: RustTreeNodeKind::Tuple,
            arity: treedefs.len(),
            num_leaves: total_leaves,
            num_nodes: total_nodes + 1,
            aux_data: RustTreeAuxValue::none(),
            custom_name: None,
        });
        Self {
            nodes: Arc::from(nodes),
            registry: registry.clone(),
        }
    }

    pub fn compose(&self, inner: &RustTreeDef) -> Self {
        let mut out_nodes: Vec<RustTreeNodeSpec> = Vec::new();
        let mut counts_stack: Vec<(usize, usize)> = Vec::new();
        for node in self.nodes.iter() {
            if node.kind == RustTreeNodeKind::Leaf {
                out_nodes.extend(inner.nodes.iter().cloned());
                counts_stack.push((inner.num_leaves(), inner.num_nodes()));
            } else {
                let start = counts_stack.len() - node.arity;
                let mut sum_leaves = 0;
                let mut sum_nodes = 1;
                for &(cl, cn) in &counts_stack[start..] {
                    sum_leaves += cl;
                    sum_nodes += cn;
                }
                counts_stack.truncate(start);
                counts_stack.push((sum_leaves, sum_nodes));
                out_nodes.push(RustTreeNodeSpec {
                    kind: node.kind.clone(),
                    arity: node.arity,
                    num_leaves: sum_leaves,
                    num_nodes: sum_nodes,
                    aux_data: node.aux_data.clone(),
                    custom_name: node.custom_name.clone(),
                });
            }
        }
        Self {
            nodes: Arc::from(out_nodes),
            registry: self.registry.clone(),
        }
    }

    pub fn unflatten(&self, leaves: Vec<RustTreeValue>) -> Result<RustTreeValue, SourceError> {
        let expected = self.num_leaves();
        if leaves.len() != expected {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                format!(
                    "Expected {} leaves when unflattening, got {}",
                    expected,
                    leaves.len()
                ),
            ));
        }
        let mut leaf_iter = leaves.into_iter();
        let mut stack: Vec<RustTreeValue> = Vec::new();
        for node in self.nodes.iter() {
            match node.kind {
                RustTreeNodeKind::Leaf => {
                    stack.push(leaf_iter.next().expect("leaf count validated"));
                }
                RustTreeNodeKind::None => {
                    stack.push(rusttree_none());
                }
                RustTreeNodeKind::Tuple => {
                    let start = stack.len() - node.arity;
                    let children = stack.split_off(start);
                    stack.push(Arc::new(RustTreeTuple(children)));
                }
                RustTreeNodeKind::List => {
                    let start = stack.len() - node.arity;
                    let children = stack.split_off(start);
                    stack.push(Arc::new(RustTreeList(children)));
                }
                RustTreeNodeKind::Dict => {
                    let start = stack.len() - node.arity;
                    let children = stack.split_off(start);
                    let keys = node.aux_data.downcast_ref::<Vec<String>>().ok_or_else(|| {
                        SourceError::new(
                            SourceErrorClass::ValueError,
                            "missing dict key metadata in RustTreeDef",
                        )
                    })?;
                    let mut map = BTreeMap::new();
                    for (k, v) in keys.iter().zip(children) {
                        map.insert(k.clone(), v);
                    }
                    stack.push(Arc::new(RustTreeDict(map)));
                }
                RustTreeNodeKind::Custom(type_id) | RustTreeNodeKind::Dataclass(type_id) => {
                    let start = stack.len() - node.arity;
                    let children = stack.split_off(start);
                    let reg = self.registry.custom_registration(type_id).ok_or_else(|| {
                        SourceError::new(
                            SourceErrorClass::ValueError,
                            format!(
                                "custom RustTree node {:?} is not registered in this registry",
                                node.custom_name
                            ),
                        )
                    })?;
                    stack.push((reg.unflatten)(&node.aux_data, children)?);
                }
            }
        }
        Ok(stack.pop().unwrap_or_else(rusttree_none))
    }

    pub fn flatten_up_to(&self, full_tree: &RustTreeValue) -> Result<Vec<RustTreeValue>, SourceError> {
        let mut out = Vec::with_capacity(self.num_leaves());
        self.flatten_up_to_slice(&self.nodes, full_tree, &mut out)?;
        Ok(out)
    }

    fn flatten_up_to_slice(
        &self,
        slice: &[RustTreeNodeSpec],
        tree: &RustTreeValue,
        out: &mut Vec<RustTreeValue>,
    ) -> Result<(), SourceError> {
        let root = slice.last().expect("non-empty RustTreeDef slice");
        if root.kind == RustTreeNodeKind::Leaf {
            out.push(Arc::clone(tree));
            return Ok(());
        }
        let Some((kind, _, pairs, aux)) = self.registry.try_flatten_node(tree, false, true)? else {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                format!("Expected RustTree node {:?}, got leaf", root.kind),
            ));
        };
        if kind != root.kind || pairs.len() != root.arity || aux != root.aux_data {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                format!(
                    "RustTree structure mismatch: expected {:?} (arity {}, aux {}), got {:?} (arity {}, aux {})",
                    root.kind,
                    root.arity,
                    root.aux_data,
                    kind,
                    pairs.len(),
                    aux
                ),
            ));
        }
        let mut child_slices = Vec::with_capacity(root.arity);
        let mut end = slice.len() - 1;
        for _ in 0..root.arity {
            let child_len = slice[end - 1].num_nodes;
            let start = end - child_len;
            child_slices.push(&slice[start..end]);
            end = start;
        }
        child_slices.reverse();
        for (child_slice, (_, child_val)) in child_slices.into_iter().zip(pairs) {
            self.flatten_up_to_slice(child_slice, &child_val, out)?;
        }
        Ok(())
    }

    pub fn walk<R, FNode, FLeaf>(
        &self,
        mut f_node: FNode,
        mut f_leaf: FLeaf,
        leaves: Vec<RustTreeValue>,
    ) -> Result<R, SourceError>
    where
        FNode: FnMut(&RustTreeNodeSpec, Vec<R>) -> Result<R, SourceError>,
        FLeaf: FnMut(RustTreeValue) -> Result<R, SourceError>,
    {
        if leaves.len() != self.num_leaves() {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                format!(
                    "Expected {} leaves for walk, got {}",
                    self.num_leaves(),
                    leaves.len()
                ),
            ));
        }
        let mut leaf_iter = leaves.into_iter();
        let mut stack: Vec<R> = Vec::new();
        for node in self.nodes.iter() {
            if node.kind == RustTreeNodeKind::Leaf {
                stack.push(f_leaf(leaf_iter.next().expect("leaf count validated"))?);
            } else {
                let start = stack.len() - node.arity;
                let children = stack.split_off(start);
                stack.push(f_node(node, children)?);
            }
        }
        stack.pop().ok_or_else(|| {
            SourceError::new(SourceErrorClass::ValueError, "empty RustTreeDef in walk")
        })
    }

    fn format_slice(&self, slice: &[RustTreeNodeSpec]) -> String {
        let root = slice.last().expect("non-empty RustTreeDef slice");
        if root.kind == RustTreeNodeKind::Leaf {
            return "*".to_owned();
        }
        if root.kind == RustTreeNodeKind::None {
            return "None".to_owned();
        }
        let mut child_strs = Vec::with_capacity(root.arity);
        let mut end = slice.len() - 1;
        for _ in 0..root.arity {
            let child_len = slice[end - 1].num_nodes;
            let start = end - child_len;
            child_strs.push(self.format_slice(&slice[start..end]));
            end = start;
        }
        child_strs.reverse();
        match &root.kind {
            RustTreeNodeKind::Leaf => "*".to_owned(),
            RustTreeNodeKind::None => "None".to_owned(),
            RustTreeNodeKind::Tuple => match child_strs.as_slice() {
                [] => "()".to_owned(),
                [single] => format!("({single},)"),
                many => format!("({})", many.join(", ")),
            },
            RustTreeNodeKind::List => format!("[{}]", child_strs.join(", ")),
            RustTreeNodeKind::Dict => {
                let keys = root
                    .aux_data
                    .downcast_ref::<Vec<String>>()
                    .map(Vec::as_slice)
                    .unwrap_or(&[]);
                let entries: Vec<String> = keys
                    .iter()
                    .zip(child_strs)
                    .map(|(k, v)| format!("{}: {v}", python_repr(k)))
                    .collect();
                format!("{{{}}}", entries.join(", "))
            }
            RustTreeNodeKind::Custom(_) | RustTreeNodeKind::Dataclass(_) => {
                let name = root.custom_name.as_deref().unwrap_or("Custom");
                format!(
                    "CustomNode({name}[{}], [{}])",
                    root.aux_data.repr_str(),
                    child_strs.join(", ")
                )
            }
        }
    }
}

impl fmt::Debug for RustTreeDef {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "RustTreeDef({})", self.format_slice(&self.nodes))
    }
}

impl fmt::Display for RustTreeDef {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "RustTreeDef({})", self.format_slice(&self.nodes))
    }
}

pub fn tree_flatten(
    tree: &RustTreeValue,
    is_leaf: Option<&dyn Fn(&RustTreeValue) -> bool>,
) -> Result<(Vec<Leaf>, RustTreeDef), SourceError> {
    default_registry().flatten(tree, is_leaf)
}

pub fn tree_unflatten(treedef: &RustTreeDef, leaves: Vec<Leaf>) -> Result<RustTreeValue, SourceError> {
    treedef.unflatten(leaves)
}

pub fn tree_leaves(
    tree: &RustTreeValue,
    is_leaf: Option<&dyn Fn(&RustTreeValue) -> bool>,
) -> Result<Vec<Leaf>, SourceError> {
    Ok(tree_flatten(tree, is_leaf)?.0)
}

pub fn tree_leaves_checked(
    treedef_expected: &RustTreeDef,
    tree: &RustTreeValue,
) -> Result<Vec<Leaf>, SourceError> {
    let (flat_vals, treedef_actual) = tracing_registry().flatten(tree, None)?;
    if &treedef_actual != treedef_expected {
        return Err(SourceError::new(
            SourceErrorClass::AssertionError,
            format!("treedef mismatch: {treedef_actual} != {treedef_expected}"),
        ));
    }
    Ok(flat_vals)
}

pub fn tree_structure(
    tree: &RustTreeValue,
    is_leaf: Option<&dyn Fn(&RustTreeValue) -> bool>,
) -> Result<RustTreeDef, SourceError> {
    Ok(tree_flatten(tree, is_leaf)?.1)
}

pub fn treedef_tuple(treedefs: &[RustTreeDef]) -> RustTreeDef {
    RustTreeDef::tuple(default_registry(), treedefs)
}

pub fn treedef_tuple_tracing_registry(treedefs: &[RustTreeDef]) -> RustTreeDef {
    RustTreeDef::tuple(tracing_registry(), treedefs)
}

pub fn treedef_children(treedef: &RustTreeDef) -> Vec<RustTreeDef> {
    treedef.children()
}

pub fn treedef_is_leaf(treedef: &RustTreeDef) -> bool {
    treedef.is_leaf()
}

pub fn treedef_is_strict_leaf(treedef: &RustTreeDef) -> bool {
    treedef.is_strict_leaf()
}

pub fn all_leaves(
    items: &[RustTreeValue],
    is_leaf: Option<&dyn Fn(&RustTreeValue) -> bool>,
) -> Result<bool, SourceError> {
    for item in items {
        let leaves = tree_leaves(item, is_leaf)?;
        if leaves.len() != 1 || !Arc::ptr_eq(&leaves[0], item) {
            return Ok(false);
        }
    }
    Ok(true)
}

pub fn is_tree_node(type_id: TypeId) -> bool {
    default_registry().is_node(type_id)
}

#[allow(clippy::too_many_arguments)]
fn register_rusttree_node_kind(
    type_id: TypeId,
    type_name: String,
    flatten: FlattenFn,
    flatten_full: Option<FlattenFn>,
    unflatten: UnflattenFn,

    flatten_with_keys: Option<FlattenWithKeysFn>,
    dataclass_meta: Option<DataclassMetaFn>,
    dataclass_data: Option<DataclassDataFn>,
    dataclass_data_fields: Option<Arc<[String]>>,
    dataclass_data_count: usize,
    dataclass: bool,
    registry: Option<&RustTreeRegistry>,
) -> Result<(), SourceError> {
    ensure_rusttree_class_registrations()?;
    let _guard = RUSTTREE_REGISTRATION_LOCK
        .lock()
        .expect("RustTree registration lock poisoned");
    let registries: Vec<&RustTreeRegistry> =
        registry.map_or_else(|| all_registries().to_vec(), |registry| vec![registry]);
    if registries
        .iter()
        .any(|registry| registry.custom_registration(type_id).is_some())
    {
        let message = if dataclass {
            format!("Duplicate custom dataclass RustTreeDef type registration for {type_name}.")
        } else {
            format!("Duplicate custom RustTreeDef type registration for {type_name}.")
        };
        return Err(SourceError::new(SourceErrorClass::ValueError, message));
    }
    for registry in registries {
        registry.register_node(
            type_id,
            type_name.clone(),
            Arc::clone(&flatten),
            flatten_full.as_ref().map(Arc::clone),
            Arc::clone(&unflatten),
            flatten_with_keys.clone(),
            dataclass_meta.as_ref().map(Arc::clone),
            dataclass_data.as_ref().map(Arc::clone),
            dataclass_data_fields.as_ref().map(Arc::clone),
            dataclass_data_count,
            dataclass,
        )?;
    }
    Ok(())
}

pub fn register_rusttree_node(
    type_id: TypeId,
    type_name: impl Into<String>,
    flatten: FlattenFn,
    unflatten: UnflattenFn,
    flatten_with_keys: Option<FlattenWithKeysFn>,
) -> Result<(), SourceError> {
    register_rusttree_node_kind(
        type_id,
        type_name.into(),
        flatten,
        None,
        unflatten,
        flatten_with_keys,
        None,
        None,
        None,
        0,
        false,
        None,
    )
}
pub fn register_rusttree_with_keys(
    type_id: TypeId,
    type_name: impl Into<String>,
    flatten_with_keys: FlattenWithKeysFn,
    unflatten: UnflattenFn,
    flatten: Option<FlattenFn>,
) -> Result<(), SourceError> {
    let flatten_fn = match flatten {
        Some(f) => f,
        None => {
            let fwk = Arc::clone(&flatten_with_keys);
            Arc::new(move |value: &RustTreeValue| {
                let (pairs, aux) = fwk(value)?;
                Ok((pairs.into_iter().map(|(_, v)| v).collect(), aux))
            })
        }
    };
    register_rusttree_node(
        type_id,
        type_name,
        flatten_fn,
        unflatten,
        Some(flatten_with_keys),
    )
}
pub fn register_dataclass<T>(class: ClassToken) -> Result<ClassToken, SourceError>
where
    T: RustTreeDataclass,
{
    register_dataclass_with_fields::<T>(class, T::DATA_FIELDS, T::META_FIELDS, T::DROP_FIELDS)
}

pub fn register_dataclass_with_fields<T>(
    class: ClassToken,
    data_fields: Option<&[&str]>,
    meta_fields: Option<&[&str]>,
    drop_fields: &[&str],
) -> Result<ClassToken, SourceError>
where
    T: RustTreeDataclass,
{
    register_dataclass_with_descriptors::<T>(class, data_fields, meta_fields, drop_fields, None)
}

fn python_repr_class(name: &str) -> String {
    format!("<class {}>", python_repr(name))
}
fn python_repr_field_list(fields: &[&str]) -> String {
    format!(
        "[{}]",
        fields
            .iter()
            .map(|field| python_repr(field))
            .collect::<Vec<_>>()
            .join(", "),
    )
}

fn python_repr_optional_field_list(fields: Option<&[&str]>) -> String {
    fields.map_or_else(|| "None".to_owned(), python_repr_field_list)
}

fn python_repr_field_set(fields: &BTreeSet<&str>) -> String {
    if fields.is_empty() {
        "set()".to_owned()
    } else {
        format!(
            "{{{}}}",
            fields
                .iter()
                .map(|field| python_repr(field))
                .collect::<Vec<_>>()
                .join(", "),
        )
    }
}
fn dataclass_metadata<T: RustTreeDataclass>() -> Option<&'static [RustTreeDataclassField]> {
    T::DATACLASS_FIELDS.or_else(|| {
        inventory::iter::<RustTreeDataclassMetadataRegistration>()
            .find(|registration| registration.matches::<T>())
            .map(RustTreeDataclassMetadataRegistration::fields)
    })
}

pub fn register_dataclass_with_descriptors<T>(
    class: ClassToken,
    data_fields: Option<&[&str]>,
    meta_fields: Option<&[&str]>,
    drop_fields: &[&str],
    descriptors: Option<&'static [RustTreeDataclassField]>,
) -> Result<ClassToken, SourceError>
where
    T: RustTreeDataclass,
{
    register_dataclass_with_descriptors_in::<T>(
        None,
        class,
        data_fields,
        meta_fields,
        drop_fields,
        descriptors,
    )
}

/// Register a dataclass in exactly one supplied registry.
pub fn register_dataclass_with_registry<T>(
    registry: &RustTreeRegistry,
    class: ClassToken,
    data_fields: Option<&[&str]>,
    meta_fields: Option<&[&str]>,
    drop_fields: &[&str],
) -> Result<ClassToken, SourceError>
where
    T: RustTreeDataclass,
{
    register_dataclass_with_descriptors_in::<T>(
        Some(registry),
        class,
        data_fields,
        meta_fields,
        drop_fields,
        None,
    )
}
fn register_dataclass_with_descriptors_in<T>(
    registry: Option<&RustTreeRegistry>,
    class: ClassToken,
    data_fields: Option<&[&str]>,
    meta_fields: Option<&[&str]>,
    drop_fields: &[&str],
    descriptors: Option<&'static [RustTreeDataclassField]>,
) -> Result<ClassToken, SourceError>
where
    T: RustTreeDataclass,
{
    let descriptors = descriptors.or_else(dataclass_metadata::<T>);
    let (data_fields, meta_fields): (Vec<&str>, Vec<&str>) = match (data_fields, meta_fields) {
        (Some(data), Some(meta)) => (data.to_vec(), meta.to_vec()),
        (Some(_), None) | (None, Some(_)) => {
            return Err(SourceError::new(
                SourceErrorClass::TypeError,
                format!(
                    "register_dataclass: data_fields and meta_fields must both be specified when either is specified. Got data_fields={} meta_fields={}.",
                    python_repr_optional_field_list(data_fields),
                    python_repr_optional_field_list(meta_fields)
                ),
            ));
        }
        (None, None) => {
            let descriptors = descriptors.ok_or_else(|| {
                SourceError::new(
                    SourceErrorClass::TypeError,
                    format!(
                        "register_dataclass: data_fields and meta_fields are required when nodetype is not a dataclass. Got nodetype={}.",
                        python_repr_class(class.descriptor().display_name())
                    ),
                )
            })?;
            let data = descriptors
                .iter()
                .filter(|field| !field.static_ && !drop_fields.contains(&field.name))
                .map(|field| field.name)
                .collect();
            let meta = descriptors
                .iter()
                .filter(|field| field.static_ && !drop_fields.contains(&field.name))
                .map(|field| field.name)
                .collect();
            (data, meta)
        }
    };

    if let Some(descriptors) = descriptors {
        let init_fields: BTreeSet<&str> = descriptors
            .iter()
            .filter(|field| field.init && !drop_fields.contains(&field.name))
            .map(|field| field.name)
            .collect();
        let registered_fields: BTreeSet<&str> = data_fields
            .iter()
            .chain(meta_fields.iter())
            .copied()
            .collect();
        if registered_fields != init_fields {
            let missing: BTreeSet<&str> = init_fields
                .difference(&registered_fields)
                .copied()
                .collect();
            let unexpected: BTreeSet<&str> = registered_fields
                .difference(&init_fields)
                .copied()
                .collect();
            let mut message = "data_fields and meta_fields must include all dataclass fields with ``init=True`` and only them.".to_owned();
            if !missing.is_empty() {
                message.push_str(&format!(
                    " Missing fields: {}. Add them to drop_fields to suppress this error.",
                    python_repr_field_set(&missing)
                ));
            }
            if !unexpected.is_empty() {
                message.push_str(&format!(
                    " Unexpected fields: {}.",
                    python_repr_field_set(&unexpected)
                ));
            }
            return Err(SourceError::new(SourceErrorClass::ValueError, message));
        }
    }

    let overlap: BTreeSet<&str> = data_fields
        .iter()
        .copied()
        .collect::<BTreeSet<_>>()
        .intersection(&meta_fields.iter().copied().collect())
        .copied()
        .collect();
    if !overlap.is_empty() {
        return Err(SourceError::new(
            SourceErrorClass::ValueError,
            format!(
                "data_fields and meta_fields must not overlap. Overlapping fields: {}.",
                python_repr_field_set(&overlap)
            ),
        ));
    }

    let data_fields: Vec<String> = data_fields
        .iter()
        .map(|field| (*field).to_owned())
        .collect();
    let meta_fields: Vec<String> = meta_fields
        .iter()
        .map(|field| (*field).to_owned())
        .collect();
    let flatten_data_fields = data_fields.clone();
    let flatten_meta_fields = meta_fields.clone();
    let flatten: FlattenFn = Arc::new(move |value| {
        let typed = (&**value as &dyn Any).downcast_ref::<T>().ok_or_else(|| {
            SourceError::new(
                SourceErrorClass::TypeError,
                "rusttree dataclass type mismatch",
            )
        })?;
        let mut children = Vec::with_capacity(flatten_data_fields.len());
        for field in &flatten_data_fields {
            match typed.dataclass_get_field(field)? {
                RustTreeDataclassFieldValue::Data(child) => children.push(child),
                RustTreeDataclassFieldValue::Meta(_) => {
                    return Err(SourceError::new(
                        SourceErrorClass::TypeError,
                        format!("dataclass field `{field}` is not a data field"),
                    ));
                }
            }
        }
        let mut meta = Vec::with_capacity(flatten_meta_fields.len());
        for field in &flatten_meta_fields {
            match typed.dataclass_get_field(field)? {
                RustTreeDataclassFieldValue::Meta(value) => meta.push((field.clone(), value)),
                RustTreeDataclassFieldValue::Data(_) => {
                    return Err(SourceError::new(
                        SourceErrorClass::TypeError,
                        format!("dataclass field `{field}` is not a metadata field"),
                    ));
                }
            }
        }
        Ok((children, RustTreeAuxValue::new(RustTreeDataclassAux { meta })))
    });
    let full_meta_fields = meta_fields.clone();
    let full_data_fields = data_fields.clone();
    let flatten_full: FlattenFn = Arc::new(move |value| {
        let typed = (&**value as &dyn Any).downcast_ref::<T>().ok_or_else(|| {
            SourceError::new(
                SourceErrorClass::TypeError,
                "rusttree dataclass type mismatch",
            )
        })?;
        let mut meta = Vec::with_capacity(full_meta_fields.len());
        for field in &full_meta_fields {
            match typed.dataclass_get_field(field)? {
                RustTreeDataclassFieldValue::Meta(value) => meta.push((field.clone(), value)),
                RustTreeDataclassFieldValue::Data(_) => {
                    return Err(SourceError::new(
                        SourceErrorClass::TypeError,
                        format!("dataclass field `{field}` is not a metadata field"),
                    ));
                }
            }
        }
        let mut children = Vec::with_capacity(full_data_fields.len());
        for field in &full_data_fields {
            match typed.dataclass_get_field(field)? {
                RustTreeDataclassFieldValue::Data(child) => children.push(child),
                RustTreeDataclassFieldValue::Meta(_) => {
                    return Err(SourceError::new(
                        SourceErrorClass::TypeError,
                        format!("dataclass field `{field}` is not a data field"),
                    ));
                }
            }
        }
        Ok((children, RustTreeAuxValue::new(RustTreeDataclassAux { meta })))
    });
    let callback_meta_fields = meta_fields.clone();
    let dataclass_meta: DataclassMetaFn = Arc::new(move |value| {
        let typed = (&**value as &dyn Any).downcast_ref::<T>().ok_or_else(|| {
            SourceError::new(
                SourceErrorClass::TypeError,
                "rusttree dataclass type mismatch",
            )
        })?;
        let mut meta = Vec::with_capacity(callback_meta_fields.len());
        for field in &callback_meta_fields {
            let RustTreeDataclassFieldValue::Meta(value) = typed.dataclass_get_field(field)? else {
                return Err(SourceError::new(
                    SourceErrorClass::TypeError,
                    format!("dataclass field `{field}` is not a metadata field"),
                ));
            };
            meta.push((field.clone(), value));
        }
        Ok(RustTreeAuxValue::new(RustTreeDataclassAux { meta }))
    });
    let callback_data_fields = data_fields.clone();
    let dataclass_data: DataclassDataFn = Arc::new(move |value, index| {
        let typed = (&**value as &dyn Any).downcast_ref::<T>().ok_or_else(|| {
            SourceError::new(
                SourceErrorClass::TypeError,
                "rusttree dataclass type mismatch",
            )
        })?;
        let field = callback_data_fields.get(index).ok_or_else(|| {
            SourceError::new(
                SourceErrorClass::IndexError,
                "dataclass data field index out of range",
            )
        })?;
        let RustTreeDataclassFieldValue::Data(child) = typed.dataclass_get_field(field)? else {
            return Err(SourceError::new(
                SourceErrorClass::TypeError,
                format!("dataclass field `{field}` is not a data field"),
            ));
        };
        Ok(child)
    });
    let unflatten_meta_fields = meta_fields.clone();
    let unflatten_data_fields = data_fields.clone();
    let unflatten: UnflattenFn = Arc::new(move |aux, children| {
        let dataclass_aux = aux.downcast_ref::<RustTreeDataclassAux>().ok_or_else(|| {
            SourceError::new(
                SourceErrorClass::TypeError,
                "rusttree dataclass metadata mismatch",
            )
        })?;
        if children.len() != unflatten_data_fields.len() {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                format!(
                    "dataclass expected {} data fields, got {}",
                    unflatten_data_fields.len(),
                    children.len()
                ),
            ));
        }
        if dataclass_aux.meta.len() != unflatten_meta_fields.len() {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                format!(
                    "dataclass expected {} metadata fields, got {}",
                    unflatten_meta_fields.len(),
                    dataclass_aux.meta.len()
                ),
            ));
        }
        let mut fields = Vec::with_capacity(unflatten_meta_fields.len() + children.len());
        for (expected, (name, value)) in unflatten_meta_fields.iter().zip(&dataclass_aux.meta) {
            if expected != name {
                return Err(SourceError::new(
                    SourceErrorClass::ValueError,
                    format!(
                        "dataclass metadata field mismatch: expected `{expected}`, got `{name}`"
                    ),
                ));
            }
            fields.push((name.clone(), RustTreeDataclassFieldValue::Meta(value.clone())));
        }
        for (name, child) in unflatten_data_fields.iter().zip(children) {
            fields.push((name.clone(), RustTreeDataclassFieldValue::Data(child)));
        }
        Ok(Arc::new(T::dataclass_construct(fields)?) as RustTreeValue)
    });
    register_rusttree_node_kind(
        TypeId::of::<T>(),
        class.descriptor().display_name().to_owned(),
        flatten,
        Some(flatten_full),
        unflatten,
        None,
        Some(dataclass_meta),
        Some(dataclass_data),
        Some(Arc::from(data_fields.clone())),
        data_fields.len(),
        true,
        registry,
    )?;
    Ok(class)
}
pub fn register_rusttree_node_class<T>(class: ClassToken) -> Result<ClassToken, SourceError>
where
    T: RustTreeNodeClass,
{
    let flatten: FlattenFn = Arc::new(|value| {
        let typed = (&**value as &dyn Any).downcast_ref::<T>().ok_or_else(|| {
            SourceError::new(
                SourceErrorClass::TypeError,
                "rusttree node class type mismatch",
            )
        })?;
        typed.tree_flatten()
    });
    let unflatten: UnflattenFn =
        Arc::new(|aux, children| Ok(Arc::new(T::tree_unflatten(aux, children)?) as RustTreeValue));
    register_rusttree_node(
        TypeId::of::<T>(),
        class.descriptor().display_name().to_owned(),
        flatten,
        unflatten,
        None,
    )?;
    Ok(class)
}

pub fn register_rusttree_with_keys_class<T>(class: ClassToken) -> Result<ClassToken, SourceError>
where
    T: RustTreeWithKeysClass,
{
    let flatten_with_keys: FlattenWithKeysFn = Arc::new(|value| {
        let typed = (&**value as &dyn Any).downcast_ref::<T>().ok_or_else(|| {
            SourceError::new(
                SourceErrorClass::TypeError,
                "keyed rusttree node class type mismatch",
            )
        })?;
        typed.tree_flatten_with_keys()
    });
    let plain_method = T::PLAIN_TREE_FLATTEN;
    let flatten: FlattenFn = match plain_method {
        Some(method) => Arc::new(move |value| {
            let typed = (&**value as &dyn Any).downcast_ref::<T>().ok_or_else(|| {
                SourceError::new(
                    SourceErrorClass::TypeError,
                    "keyed rusttree node class type mismatch",
                )
            })?;
            method(typed)
        }),
        None => {
            let keyed_method: FlattenWithKeysFn = Arc::clone(&flatten_with_keys);
            Arc::new(move |value| {
                let (pairs, aux) = keyed_method(value)?;
                Ok((pairs.into_iter().map(|(_, child)| child).collect(), aux))
            })
        }
    };
    let unflatten: UnflattenFn =
        Arc::new(|aux, children| Ok(Arc::new(T::tree_unflatten(aux, children)?) as RustTreeValue));
    register_rusttree_node(
        TypeId::of::<T>(),
        class.descriptor().display_name().to_owned(),
        flatten,
        unflatten,
        Some(flatten_with_keys),
    )?;
    Ok(class)
}
pub fn register_static<T>() -> Result<(), SourceError>
where
    T: Eq + Hash + Clone + fmt::Debug + Send + Sync + 'static,
{
    let type_id = TypeId::of::<T>();
    let type_name = std::any::type_name::<T>();
    let flatten_with_keys: FlattenWithKeysFn = Arc::new(|val: &RustTreeValue| {
        let typed = (&**val as &dyn Any).downcast_ref::<T>().ok_or_else(|| {
            SourceError::new(SourceErrorClass::TypeError, "static RustTree type mismatch")
        })?;
        Ok((Vec::new(), RustTreeAuxValue::new(typed.clone())))
    });
    let unflatten: UnflattenFn = Arc::new(|aux: &RustTreeAuxValue, children: Vec<RustTreeValue>| {
        if !children.is_empty() {
            return Err(SourceError::new(
                SourceErrorClass::ValueError,
                "static RustTree node expects zero children",
            ));
        }
        let typed = aux.downcast_ref::<T>().ok_or_else(|| {
            SourceError::new(SourceErrorClass::TypeError, "static RustTree aux mismatch")
        })?;
        Ok(Arc::new(typed.clone()))
    });
    register_rusttree_with_keys(type_id, type_name, flatten_with_keys, unflatten, None)
}

