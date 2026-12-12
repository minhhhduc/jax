extern crate jax;

struct Invalid;

impl Invalid {
    #[jax::_src::linear_util::property(extra)]
    fn getter(&self) {}
}

fn main() {}
