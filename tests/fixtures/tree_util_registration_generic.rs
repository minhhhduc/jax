use jax::_src::tree_util::register_rusttree_node_class;

#[register_rusttree_node_class]
struct GenericNode<T>(T);

fn main() {}