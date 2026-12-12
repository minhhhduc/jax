extern crate jax;

#[jax::_src::deprecations::dataclass(init = generated, eq = derive)]
struct Generic<T> {
    value: T,
}

fn main() {
    let left = Generic::new(1.0_f64);
    let right = Generic::new(1.0_f64);
    assert!(left == right);
}
