use jax::_src::tree_util::register_dataclass;

#[register_dataclass(data_fields = [1], meta_fields = [])]
struct InvalidDataclass;

fn main() {}