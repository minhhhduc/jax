use jax::_src::tree_util::register_pytree_node_class;

#[register_pytree_node_class]
struct GenericNode<T>(T);

fn main() {}