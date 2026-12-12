extern crate jax;

struct Invalid;

impl Invalid {
    #[jax::_src::linear_util::property]
    extern "C" fn getter(&self) {}
}

fn main() {}
