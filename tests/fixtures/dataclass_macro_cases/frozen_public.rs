extern crate jax;

#[jax::_src::deprecations::dataclass(frozen, slots, init = preserve, eq = preserve)]
struct Invalid {
    pub value: bool,
}
