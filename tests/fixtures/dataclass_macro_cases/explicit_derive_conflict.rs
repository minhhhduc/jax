use jax::_src::deprecations::dataclass;

#[dataclass(eq = derive, repr = source_bool)]
#[derive(Debug, PartialEq, Eq)]
struct ConflictingDerives {
    value: bool,
}

fn main() {}
