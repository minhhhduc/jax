extern crate jax;

#[jax::_src::deprecations::dataclass(init = generated)]
struct Invalid {
    #[dataclass(default = String::new())]
    value: String,
}
