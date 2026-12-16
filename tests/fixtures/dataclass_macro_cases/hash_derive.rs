extern crate jax;

#[jax::_src::deprecations::dataclass(hash = derive)]
struct Invalid {
    values: Vec<String>,
}
