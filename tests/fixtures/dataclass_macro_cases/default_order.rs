use jax::_src::deprecations::dataclass;

#[dataclass(init = generated)]
struct DefaultOrder {
    #[dataclass(default = false)]
    first: bool,
    required: bool,
}

fn main() {}
