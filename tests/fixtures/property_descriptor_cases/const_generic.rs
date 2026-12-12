extern crate jax;

struct Invalid;

impl Invalid {
    #[jax::_src::linear_util::property]
    fn getter<const N: usize>(&self) {}
}

fn main() {}
