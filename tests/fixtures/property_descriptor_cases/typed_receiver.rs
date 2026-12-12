extern crate jax;

struct Invalid;

impl Invalid {
    #[jax::_src::linear_util::property]
    fn getter(self: Box<Self>) {}
}

fn main() {}
