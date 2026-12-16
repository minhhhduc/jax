extern crate jax;

#[jax::_src::deprecations::dataclass(init = preserve, order = preserve, eq = none)]
struct ManualOrder {
    value: bool,
}

fn main() {
    let _ = ManualOrder { value: true };
}
