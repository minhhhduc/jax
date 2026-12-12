use jax::_src::deprecations::dataclass;

#[dataclass(slots, slots)]
struct DuplicateOption {
    value: bool,
}

fn main() {}
